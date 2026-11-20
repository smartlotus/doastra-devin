def outer_ok():
    def writer():
        return later          # legal: bound in the enclosing function further down
    later = [1, 2]
    return writer()
def outer_bad():
    def writer():
        return never_bound    # a genuine cross-scope miss
    return writer()
