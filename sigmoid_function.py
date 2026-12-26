import numpy as np
import matplotlib.pyplot as plt
import os

z = np.linspace(-10, 10, 200)
sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(8, 5))

plt.plot(z, sigmoid, label="Sigmoid Function")
plt.axhline(y=0.5, linestyle="--", label="Threshold = 0.5")
plt.axvline(x=0, linestyle="--")

plt.xlabel("Linear Model Score (z)")
plt.ylabel("Probability")
plt.title("Sigmoid Function - Logistic Regression")
plt.legend()
plt.grid(True)

os.makedirs("screenshots", exist_ok=True)

plt.savefig("screenshots/sigmoid_function.png",
            dpi=300, bbox_inches="tight")

plt.show()

print("Sigmoid graph saved successfully!")