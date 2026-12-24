| model                                |   val_pr_auc |   test_pr_auc |   test_roc_auc |   test_recall_at_0.5pct_fpr |   train_seconds |
|:-------------------------------------|-------------:|--------------:|---------------:|----------------------------:|----------------:|
| Logistic Regression                  |       0.8462 |        0.8788 |         0.996  |                      0.8926 |             0.4 |
| Random Forest                        |       0.978  |        0.9606 |         0.9928 |                      0.9587 |            12.6 |
| Gradient Boosting                    |       0.9843 |        0.9594 |         0.9977 |                      0.9504 |             1.7 |
| Gradient Boosting + Isolation Forest |       0.8479 |        0.8615 |         0.9553 |                      0.9091 |             2   |