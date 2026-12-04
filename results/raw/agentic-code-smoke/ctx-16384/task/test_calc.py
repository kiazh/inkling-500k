from calc import add, mean

assert add(2, 3) == 5, f"add(2,3)={add(2,3)}"
assert add(-1, 1) == 0
assert mean([1, 2, 3]) == 2
print("PASS")
