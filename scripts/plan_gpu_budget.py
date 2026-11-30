"""Estimate rental cost from an actual quote; does not access or spend account funds."""
import argparse
from decimal import Decimal, ROUND_FLOOR, InvalidOperation
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def amount(value, name):
    result=Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError(name+' must be a finite nonnegative number')
    return result


def plan(config, quoted_price=None, hours=None, other_costs=None):
    total=amount(config['total_budget_rmb'],'total budget')
    reserve=amount(config['reserve_rmb'],'reserve')
    other=amount(other_costs if other_costs is not None else config['confirmed_other_costs_rmb'],'other costs')
    available=total-reserve-other
    if available < 0:raise ValueError('Reserve and confirmed costs exceed total budget')
    calendar=amount(config['calendar_hours'],'calendar hours')
    if calendar == 0:raise ValueError('Calendar hours must be positive')
    selected=amount(hours if hours is not None else config['planned_gpu_hours'],'planned GPU hours')
    if selected > calendar:raise ValueError('Planned GPU hours exceed the calendar window')
    price=quoted_price if quoted_price is not None else config.get('hourly_price_rmb')
    result={'total_budget_rmb':float(total),'reserve_rmb':float(reserve),
            'confirmed_other_costs_rmb':float(other),'available_gpu_budget_rmb':float(available),
            'planned_gpu_hours':float(selected),'calendar_hours':float(calendar),
            'continuous_week_hourly_ceiling_rmb':float(available/calendar),
            'account_accessed':False,'automatic_spending_limit_enforced':False,
            'notice':'预算估算；实际账单以订单和平台为准。本工具不会购买、关机或限制账号支出。'}
    if price is None:
        return {**result,'status':'awaiting_actual_quote','hourly_price_rmb':None,
                'planned_cost_with_reserve_rmb':None,'planned_hours_fit_budget':None}
    price=amount(price,'hourly price')
    if price == 0:raise ValueError('Hourly price must be positive')
    spend=price*selected+other+reserve
    minutes=int((min(available/price,calendar)*60).to_integral_value(rounding=ROUND_FLOOR))
    return {**result,'status':'estimate_from_user_quote','hourly_price_rmb':float(price),
            'planned_cost_with_reserve_rmb':float(spend),'planned_hours_fit_budget':spend <= total,
            'max_gpu_minutes_with_reserve':minutes,'max_gpu_hours_rounded_down':minutes//60,
            'continuous_week_cost_with_reserve_rmb':float(price*calendar+other+reserve)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='200元租卡预算估算，不购买实例')
    parser.add_argument('--config',default='configs/rental_budget.json')
    parser.add_argument('--hourly-price',help='订单实际GPU小时价；不能填网上未核实参考价')
    parser.add_argument('--hours',help='本次预计GPU累计小时')
    parser.add_argument('--other-costs',help='已确认的其他费用；与预留额分别计入')
    parser.add_argument('--output',default='outputs/budget/rental_plan.json')
    args=parser.parse_args()
    def path(value):
        p=Path(value);return p if p.is_absolute() else ROOT/p
    try:
        config=json.loads(path(args.config).read_text(encoding='utf-8-sig'))
        result=plan(config,args.hourly_price,args.hours,args.other_costs)
        target=path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False,indent=2))
        raise SystemExit(0 if result.get('planned_hours_fit_budget') is not False else 2)
    except (ValueError,OSError,KeyError,InvalidOperation) as error:
        parser.exit(2,'预算计算失败：'+str(error)+'\n')
