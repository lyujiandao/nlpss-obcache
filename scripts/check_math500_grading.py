from evaluation.math500_grading import boxed_answers,grade_math

assert boxed_answers(r"Answer: \boxed{\frac{14}{3}}") == [r"\frac{14}{3}"]
assert grade_math(r"\boxed{\frac{14}{3}}",r"\frac{14}{3}")["correct"] is True
assert grade_math(r"\boxed{0.5}",r"\frac{1}{2}")["correct"] is True
assert grade_math(r"\boxed{p-q}","p-q")["correct"] is True
assert grade_math(r"\boxed{25}","137")["correct"] is False
assert grade_math(r"\boxed{29}","29",True)["correct"] is None
assert grade_math(r"\boxed{12}\n\boxed{29}","29")["status"] == "needs_review"
assert grade_math("there are 29 and 7", "29")["status"] == "needs_review"
assert grade_math(r"\boxed{(3,\pi/2)}",r"\left(3,\frac{\pi}{2}\right)")["correct"] is True
assert grade_math(r"\boxed{q-p}","p-q")["correct"] is False
print("10 math-grading checks passed")
