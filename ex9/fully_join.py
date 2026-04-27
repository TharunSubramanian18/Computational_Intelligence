P_S = {
    "high": 0.6,
    "low": 0.4
}

# Conditional probabilities P(L | S)
P_L_given_S = {
    ("high", "good"): 0.7,
    ("high", "poor"): 0.3,
    ("low", "good"): 0.4,
    ("low", "poor"): 0.6
}

# Conditional probabilities P(Pass | S, L)
P_P_given_SL = {
    ("high", "good", "yes"): 0.9,
    ("high", "good", "no"): 0.1,
    ("high", "poor", "yes"): 0.7,
    ("high", "poor", "no"): 0.3,
    ("low", "good", "yes"): 0.6,
    ("low", "good", "no"): 0.4,
    ("low", "poor", "yes"): 0.2,
    ("low", "poor", "no"): 0.8
}

# Function to compute joint probability
def joint_probability(study, sleep, result):
    p_s = P_S.get(study, 0)
    p_l_s = P_L_given_S.get((study, sleep), 0)
    p_p_sl = P_P_given_SL.get((study, sleep, result), 0)

    joint = p_s * p_l_s * p_p_sl
    return joint

# Generate full joint probability table
def generate_joint_table():
    studies = ["high", "low"]
    sleeps = ["good", "poor"]
    results = ["yes", "no"]

    print("\nFull Joint Probability Table:\n")
    print(f"{'Study':<10}{'Sleep':<10}{'Pass':<10}{'Probability'}")
    print("-" * 45)

    for s in studies:
        for l in sleeps:
            for r in results:
                prob = joint_probability(s, l, r)
                print(f"{s:<10}{l:<10}{r:<10}{prob:.4f}")

# Example usage
if __name__ == "__main__":
    # Single query
    jp = joint_probability("high", "good", "yes")
    print("P(High Study, Good Sleep, Pass) =", jp)

    # Full table
    generate_joint_table()