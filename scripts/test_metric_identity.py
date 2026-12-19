import pytest
from utils.financial_metrics import FINANCIAL_METRICS, MetricMatchStatus as S, match_financial_metric as match, metric_family_match

@pytest.mark.parametrize('family,text,expected', [
 ('revenue','Metric: revenue Unit: USD',S.EXACT),
 ('revenue','Metric: net sales Unit: USD',S.EQUIVALENT),
 ('revenue','Metric: segment revenue Unit: USD',S.RELATED),
 ('revenue','Metric: accrued revenue share Unit: USD',S.CONFLICTING),
 ('revenue','Metric: deferred revenue Unit: USD',S.CONFLICTING),
 ('revenue','Metric: operating income Unit: USD',S.UNKNOWN),
 ('net_income','Metric: operating income Unit: USD',S.CONFLICTING),
 ('operating_income','Metric: net income Unit: USD',S.CONFLICTING),
 ('current_assets','Metric: working capital Unit: USD',S.CONFLICTING),
 ('current_assets','Metric: total current assets Unit: USD',S.EQUIVALENT),
 ('accounts_receivable','Metric: accounts payable Unit: USD',S.CONFLICTING),
 ('inventories','Metric: cost of revenue Unit: USD',S.CONFLICTING),
 ('operating_cash_flow','Metric: cash from operations Unit: USD',S.EQUIVALENT),
 ('revenue','Metric: segment revenue Unit: USD 2022: 5 2023: 6',S.RELATED),
 ('revenue','The segment revenue was 12 million',S.RELATED),
 ('revenue','The accrued revenue share was 12 million',S.CONFLICTING),
 ('revenue','Operating profit improved',S.UNKNOWN),
])
def test_identity(family,text,expected):
 assert match(family,text).status == expected

def test_structured_overrides_incidental():
 assert match('revenue','Metric: deferred revenue Unit: USD. Total revenue increased').status == S.CONFLICTING

def test_units_and_scale():
 result=match('revenue','Metric: net sales Unit: USD millions Scale: millions')
 assert result.unit is not None and result.scale == 'millions'

def test_multi_company_and_years_are_external():
 a=match('revenue','Metric: net sales Unit: USD 2022: 4 2023: 6')
 b=match('revenue','Metric: net sales Unit: USD 2022: 8 2023: 9')
 assert a.status == b.status == S.EQUIVALENT

def test_all_families_preserved():
 assert len(FINANCIAL_METRICS)>=13
 for family, rule in FINANCIAL_METRICS.items():
  for label in rule.exact_labels:
   assert match(family, f'Metric: {label} Unit: USD').satisfies_numerical_requirement, (family,label)

def test_legacy_score():
 assert metric_family_match('revenue','Metric: segment revenue Unit: USD') < 0.90
