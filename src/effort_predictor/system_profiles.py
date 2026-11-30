"""Reviewed system drivers, joined by effective time; never inferred difficulty multipliers."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
from .common import ROOT,digest,read_json

DRIVERS={
 'architecture_type':('monolith','microservices','mixed'),
 'coupling_level':('low','medium','high'),
 'release_constraint_level':('normal','windowed','approval_heavy'),
 'test_environment_availability':('available','constrained','unavailable'),
 'automated_regression':(True,False),
}


def timestamp(value):
    result=datetime.fromisoformat(value.replace('Z','+00:00'))
    if result.tzinfo is None:raise ValueError('系统档案时间必须带时区。')
    return result.astimezone(timezone.utc)


def unknown_context(system_id,catalog_sha,reason):
    return {'system_id':system_id,'state':'unknown','catalog_sha256':catalog_sha,'profile_version':None,
            'reason':reason,'drivers':{name:{'state':'unknown','value':None,'evidence_ids':[]} for name in DRIVERS},'evidence':[]}


def resolve_system_context(system_id,config,as_of=None):
    path=Path(config.get('system_profiles',{}).get('path','data/system_profiles/profiles.json'))
    if not path.is_absolute():path=ROOT/path
    if not path.exists():return unknown_context(system_id,'none','system_catalog_not_available')
    catalog=read_json(path);sha=digest(catalog)
    if catalog.get('schema_version')!='system-profile-v1' or not isinstance(catalog.get('profiles'),list):
        raise ValueError('系统档案不符合system-profile-v1契约。')
    if as_of=='':return unknown_context(system_id,sha,'historical_estimation_time_missing')
    when=timestamp(as_of) if as_of else datetime.now(timezone.utc)
    active=[]
    for profile in catalog['profiles']:
        if profile.get('system_id')!=system_id or profile.get('review_status')!='verified':continue
        required=('profile_version','effective_from','reviewed_at','drivers','evidence')
        if any(k not in profile for k in required):raise ValueError('已核验系统档案缺少版本/时间/证据字段。')
        if timestamp(profile['effective_from'])>when or timestamp(profile['reviewed_at'])>when:continue
        if profile.get('effective_until') and timestamp(profile['effective_until'])<=when:continue
        active.append(profile)
    if not active:return unknown_context(system_id,sha,'no_reviewed_profile_available_at_estimation_time')
    if len(active)>1:
        result=unknown_context(system_id,sha,'overlapping_profile_versions_requires_review')
        result['state']='conflict'
        return result
    profile=active[0]
    evidence=profile['evidence'];eids={e['id'] for e in evidence}
    for e in evidence:
        if not e.get('source') or not e.get('source_version'):raise ValueError('系统知识证据须有来源与来源版本。')
    drivers={}
    for name,choices in DRIVERS.items():
        fact=profile['drivers'].get(name,{'state':'unknown','value':None,'evidence_ids':[]})
        state=fact.get('state');value=fact.get('value');refs=fact.get('evidence_ids',[])
        if state not in ('present','absent','unknown','conflict'):raise ValueError('系统驱动状态不合法：'+name)
        if state in ('unknown','conflict') and value is not None:raise ValueError('未知系统驱动值必须为空。')
        if state in ('present','absent'):
            if name != 'automated_regression' and state == 'absent':raise ValueError('类别型系统驱动须用present及明确类别，无法确认时用unknown。')
            if value not in choices or not refs or not set(refs)<=eids:raise ValueError('已知系统驱动缺少合法取值/证据：'+name)
            if name=='automated_regression' and (value is not (state=='present')):raise ValueError('回归自动化状态和值不一致。')
            if name=='coupling_level' and not fact.get('assessment_basis'):raise ValueError('耦合分级须记录人工核验依据，不能由LLM凭名称赋分。')
        drivers[name]=fact
    return {'system_id':system_id,'state':'present','catalog_sha256':sha,'profile_version':profile['profile_version'],
            'as_of':when.isoformat(),'reason':None,'drivers':drivers,'evidence':evidence}


def feature_values(context=None):
    context=context or unknown_context('unknown','none','not_provided')
    drivers=context['drivers']
    def category(name):
        value=drivers[name]
        return str(value['value']) if value['state'] in ('present','absent') else value['state']
    return {
      'system_profile_known_drivers_count':sum(v['state'] in ('present','absent') for v in drivers.values()),
      'system_architecture_type':category('architecture_type'),
      'system_coupling_level':category('coupling_level'),
      'release_constraint_level':category('release_constraint_level'),
      'test_environment_availability':category('test_environment_availability'),
      'automated_regression_state':drivers['automated_regression']['state'],
      'system_profile_state':context['state']}
