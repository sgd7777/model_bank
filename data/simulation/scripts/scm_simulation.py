"""Static, assumed mechanisms for requirement-level workload simulation."""
from dataclasses import dataclass, replace
from math import exp
from random import Random

from effort_predictor.features import FEATURE_NAMES, aggregate, learner_row


VERSION = 'static-workload-scm-v2'
EXCLUDED_FACTS = ('temporal_boundary', 'historical_backfill')
EXCLUDED_FEATURES = tuple(f'{name}_state' for name in EXCLUDED_FACTS)
STATIC_FEATURES = tuple(name for name in FEATURE_NAMES if name not in EXCLUDED_FEATURES)
ENVIRONMENTS = ('available', 'constrained', 'unavailable')
REUSE = ('low', 'medium', 'high')


@dataclass(frozen=True)
class System:
    id: str
    architecture: str
    coupling: int
    release: int
    environment: int
    automation: bool
    legacy: float
    reuse: int


SYSTEMS = (
    System('SIM-A', 'monolith', 1, 1, 0, True, .20, 2),
    System('SIM-B', 'mixed', 2, 2, 1, False, .53, 1),
    System('SIM-C', 'microservices', 0, 0, 0, True, .12, 2),
    System('SIM-D', 'monolith', 1, 1, 1, False, .38, 1),
    System('SIM-E', 'microservices', 2, 1, 1, True, .31, 1),
    System('SIM-F', 'mixed', 1, 2, 2, False, .65, 0),
)


@dataclass(frozen=True)
class Draw:
    system: System
    scale: float
    work_kind: str
    coverage: float
    friction: float
    dev_noise: float
    test_noise: float
    new_system: bool
    changes: dict
    rules: int
    products: int
    paths: int
    interfaces: int
    states: dict
    visibility: dict


def sample(random: Random, system: System) -> Draw:
    """Sample one requirement from the DAG with fresh noise and a fixed system profile."""
    scale = random.choices((.25, .8, 1.7, 3.2, 5.5, 9), (8, 20, 25, 23, 17, 7))[0]
    kind = random.choices(('documentation', 'logic', 'ui', 'report', 'integration', 'mixed'),
                          (4, 31, 18, 12, 19, 16))[0]
    scope = round(scale * random.uniform(.65, 1.5))
    changes = {name: 0 for name in ('business_rule', 'ui', 'reporting', 'data_exchange')}
    main = {'logic': 'business_rule', 'ui': 'ui', 'report': 'reporting', 'integration': 'data_exchange'}
    if kind in main:
        changes[main[kind]] = max(1, scope)
        for name in changes:
            if name != main[kind] and random.random() < .22 + min(.20, scope * .02):
                changes[name] = random.randint(1, max(1, scope // 2))
    elif kind == 'mixed':
        changes = {name: random.randint(1, max(1, scope)) for name in changes}
    work = sum(changes.values())
    paths = changes['data_exchange'] and random.randint(1, changes['data_exchange'] + 1)
    interfaces = paths and random.randint(0, paths + system.coupling)
    rules = (changes['business_rule'] * random.randint(1, 3) + random.randint(0, min(6, work))) if work else random.randint(0, 2)
    coverage = random.betavariate(5, 2)
    planned_tests = bool(work and random.random() < .48 + .1 * (system.release == 2))
    states = {
        'state_change': bool(changes['business_rule'] and random.random() < .55),
        'new_permission': bool(work and random.random() < .15 + .04 * (changes['ui'] > 0)),
        'reporting_implementation': bool(changes['reporting']),
        'tests_explicit': planned_tests,
    }
    visibility = {name: random.random() for name in (*states, 'physical', 'reuse', 'lifecycle', 'profile', 'conflict', 'omission')}
    return Draw(system, scale, kind, coverage, random.normalvariate(0, .16),
                random.normalvariate(0, .21), random.normalvariate(0, .23),
                random.random() < .12, changes, rules,
                (1 + random.randint(0, min(9, work + 1))) if work else random.randint(0, 2),
                paths, interfaces, states, visibility)


def workload(draw: Draw, *, mechanism='reference') -> tuple[float, float]:
    """Compute hours from latent pre-estimate facts and disturbances, before observing them."""
    system = draw.system
    change = draw.changes
    if draw.work_kind == 'documentation':
        return 0.0, 0.0
    state = draw.states
    logic, ui, report, exchange = (change[name] for name in ('business_rule', 'ui', 'reporting', 'data_exchange'))
    # Deliberately distinct paths for build, integration, test design and execution.
    build = (2 + 2.2 * logic + 2.4 * ui + 3.2 * report + 3.7 * exchange
             + 3.6 * state['new_permission'])
    integration = (1.8 * draw.interfaces + 1.45 * draw.paths) * (1 + .28 * system.coupling)
    test_design = 1.1 + 1.25 * draw.rules + .9 * ui + 1.2 * report
    test_execution = ((1.5 * draw.paths + 1.1 * draw.interfaces + .68 * draw.products
                       + 1.1 * state['state_change'])
                      * (1 + .24 * system.coupling) * (.74 if system.automation else 1.0))
    dev = (build * (1.13 - .12 * system.reuse + .33 * system.legacy) + integration
           + .8 * system.release + .36 * draw.scale) * exp(draw.friction + draw.dev_noise)
    test = (test_design + test_execution * (1 + .31 * system.environment)
            + .87 * system.release + .31 * draw.scale) * exp(draw.friction + draw.test_noise)
    if mechanism == 'high_review':
        # A team process change: more integration signoff and manual reruns.
        dev = dev * 1.20 + 1.35 * draw.interfaces
        test = test * 1.37 + 2.35 * draw.paths
    return round(dev, 3), round(test, 3)


def observed_features(draw: Draw) -> dict:
    """Project the latent DAG into the fields consumed by the existing aggregator."""
    system = draw.system
    v = draw.visibility
    coverage = draw.coverage
    conflict = v['conflict'] > coverage + .16
    incomplete = v['profile'] > coverage + .1 or coverage < .46

    def fact(name, value, *, conflict_state=False):
        visible = v[name] <= min(.98, coverage + .18)
        if conflict_state:
            return {'state': 'conflict', 'value': None}
        if not visible:
            return {'state': 'unknown', 'value': None}
        return {'state': 'absent' if value is False or value == 0 else 'present', 'value': value}

    facts = {name: fact(name, value) for name, value in draw.states.items()}
    # The shared aggregator requires these production fields. Constant placeholders
    # keep them out of the missing-fact count and the experiment drops both columns.
    facts.update({name: {'state': 'absent', 'value': False} for name in EXCLUDED_FACTS})
    facts.update({
        'technical_interface_count': fact('physical', draw.interfaces, conflict_state=conflict),
        'reuse_level': fact('reuse', REUSE[system.reuse]),
        'system_lifecycle': fact('lifecycle', 'new' if draw.new_system else 'existing'),
    })
    observed_counts = {name: max(0, count - int(incomplete and count > 1 and v['omission'] < .45))
                       for name, count in draw.changes.items()}
    ir = {
        'primary_system_id': system.id,
        'facts': facts,
        'changes': [{'type': name, 'state': 'present'} for name, count in observed_counts.items() for _ in range(count)],
        'business_rules': [{'state': 'present'} for _ in range(max(0, draw.rules - int(incomplete and draw.rules > 1)))],
        'products': [{'id': f'P{i}', 'state': 'present'} for i in range(draw.products)],
        'data_paths': [{'business_path': [system.id, f'DEP{1 + i % (system.coupling + 1)}'], 'state': 'present'}
                       for i in range(draw.paths)],
        'tests_explicit': facts['tests_explicit'],
        'conflicts': ['simulated documented conflict'] if conflict else [],
        'review_flags': ['implementation_sections_missing'] if incomplete else [],
    }
    values = {
        'architecture_type': system.architecture,
        'coupling_level': ('low', 'medium', 'high')[system.coupling],
        'release_constraint_level': ('normal', 'windowed', 'approval_heavy')[system.release],
        'test_environment_availability': ENVIRONMENTS[system.environment],
        'automated_regression': system.automation,
    }
    profile_known = v['profile'] <= .89
    drivers = {name: {'state': ('absent' if value is False else 'present') if profile_known else 'unknown',
                      'value': value if profile_known else None}
               for name, value in values.items()}
    features = aggregate(ir, {'state': 'present' if profile_known else 'unknown', 'drivers': drivers})
    return {name: features[name] for name in STATIC_FEATURES}


def static_learner_row(features: dict) -> dict:
    if set(features) != set(STATIC_FEATURES):
        raise ValueError('Unexpected columns for the static SCM experiment.')
    production_row = learner_row({**features, **dict.fromkeys(EXCLUDED_FEATURES, 'absent')})
    return {name: production_row[name] for name in STATIC_FEATURES}


def intervene(draw: Draw, node: str) -> Draw:
    if node == 'extra_interface':
        return replace(draw, interfaces=draw.interfaces + 1)
    if node == 'worse_test_environment':
        return replace(draw, system=replace(draw.system, environment=2))
    if node == 'lower_documentation':
        return replace(draw, coverage=min(draw.coverage, .3))
    raise ValueError(f'Unsupported intervention {node}')
