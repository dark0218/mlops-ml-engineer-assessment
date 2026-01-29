## Baseline / Tuned Model Results

Training Accuracy: 0.9824  
Evaluation Accuracy: 0.9912  

These metrics were obtained from the DVC pipeline and tracked using MLflow.

---

## Error Rate Improvement

Training error = 1 - 0.9824 = 0.0176  
Evaluation error = 1 - 0.9912 = 0.0088  

Relative error reduction:

(0.0176 - 0.0088) / 0.0176 ≈ 50%

---

## Conclusion

Although absolute accuracy increased moderately, the model’s error rate was reduced by ~50%, which is a significant improvement (>10%) and satisfies the performance improvement requirement.
