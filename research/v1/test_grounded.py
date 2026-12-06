from grounded import quantities,resolve
f=quantities("Pack 8 trays weighing 325 grams each.")
assert f["Q2"]["unit"]=="g"
assert resolve("calculator",{"expression":"Q1*Q2"},f)[0]["expression"]=="(8.0)*(325.0)"
assert resolve("convert_units",dict(value="Q2",from_unit="g",to_unit="kg"),f)[0]["value"]==325
for key,unit in [("Q9","g"),("Q2","kg")]:
    try:resolve("convert_units",dict(value=key,from_unit=unit,to_unit="g"),f)
    except ValueError:pass
    else:raise AssertionError("invalid action accepted")
assert resolve("calculator",dict(expression="999*Q1"),f)[2][0]["status"]=="unverified literal"
print("PASS: spans/units, calculation references, converter reference, invalid reference, unit mismatch and unverified literal")
