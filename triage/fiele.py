import sys;
sys.path.insert(0, "src")
from schema import *
from effective_facts import effective_facts
from rules import load_rules

fact = Fact(name=FactName.FEVER, status=Status.ABSENT,
               evidence="I have a fever", source=Source.CHAT, turn=1)
state = CaseState(facts=[fact])
print("Effective facts for the given state:")
print(effective_facts(state))
rules = load_rules()
print("Number of rules loaded:", len(rules.rules))
print("IDs of the loaded rules:")
for rule in rules.rules:
    print(rule.id)