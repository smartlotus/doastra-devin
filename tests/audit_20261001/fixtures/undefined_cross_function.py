import json
CONSTANT = 3
def good():
    verdict = 1
    return verdict
def bad():
    return verdict                      # bound only in another function: the S2 defect shape
def uses_global():
    return CONSTANT
def shadows(json):
    return json
class Holder:
    def method(self):
        return self.bad_thing
