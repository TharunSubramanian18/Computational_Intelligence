# Likelihoods P(S | D)
P_D = {
    "yes": 0.01,   # 1% people have disease
    "no": 0.99
}
P_S_given_D = {
    ("yes", "present"): 0.9,
    ("yes", "absent"): 0.1,
    ("no", "present"): 0.2,
    ("no", "absent"): 0.8
}

# Function to compute P(S)
def total_probability_symptom(symptom):
    total = 0
    for d in ["yes", "no"]:
        total += P_S_given_D[(d, symptom)] * P_D[d]
    return total

# Bayes theorem function
def bayes_disease(symptom):
    results = {}
    P_S = total_probability_symptom(symptom)

    for d in ["yes", "no"]:
        P_S_D = P_S_given_D[(d, symptom)]
        P_D_val = P_D[d]

        posterior = (P_S_D * P_D_val) / P_S
        results[d] = posterior

    return results

# Example usage
if __name__ == "__main__":
    symptom_input = "present"

    result = bayes_disease(symptom_input)

    print(f"\nGiven Symptom = {symptom_input}\n")
    print("Posterior Probabilities:")

    for k, v in result.items():
        print(f"P(Disease={k} | Symptom) = {v:.4f}")