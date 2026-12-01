# Viva questions

1. **Why is rank prediction a regression problem?**  
   Each observation has a numerical target. Regression estimates its position on the reference rank scale.

2. **Why implement classification as well?**  
   Broad categories have clearer decision boundaries for segmenting records and offer a separate way to measure usefulness.

3. **What do the features describe?**  
   They describe cardholder behaviour, spending, balances, risk scores, benefits and engagement. The workbook provides ranks without realized profit amounts.

4. **Why did we remove ID from the predictors?**  
   ID identifies the record and could encode ordering or assignment artefacts that fail to transfer. It is used for integrity checking and matching results.

5. **How did we map a rank to profitability?**  
   Five fixed intervals each span 100,000 positions. Rank 1 is treated as highest profitability because the source supplies no direction.

6. **What is data leakage?**  
   Leakage is information entering a model or model-selection decision that would be unavailable when the model makes a real prediction.

7. **Why split before fitting an imputer?**  
   Using holdout values to estimate replacement statistics transfers information about the holdout into the learning process.

8. **Why group records with identical predictors?**  
   Groups keep identical information together, so one copy cannot help predict another copy across a split.

9. **What does it mean for identical feature vectors to have different ranks?**  
   The available variables cannot distinguish those rows. A deterministic model using those inputs produces the same estimate for them.

10. **How do mean, median and mode imputation differ?**  
    Mean uses the arithmetic average, median uses the middle ordered value, and mode uses the most frequent observed value.

11. **When is median imputation useful?**  
    Median is less affected by extreme observations and is a reasonable baseline for skewed continuous features.

12. **How does KNN imputation work?**  
    For a missing field, it uses nearby training donors that have observed values for that field.

13. **Why use a reference subset for KNN imputation?**  
    Comparing every record to every possible donor is expensive. A reproducible training-only reference controls the cost.

14. **How did the hybrid imputer choose replacements?**  
    It combines feature semantics, concentration at the mode, skew, outlier rates and missingness with fold-fitted rules.

15. **Why use missing-value indicators?**  
    Whether a value was recorded may contain information. Indicators let the model use that information even after imputation.

16. **Why keep negative and zero values?**  
    Negative spending can reflect adjustments. Zero can represent inactivity, so both are legitimate possibilities given the definitions.

17. **What is an IQR outlier?**  
    A value below Q1 minus 1.5 times the IQR or above Q3 plus 1.5 times the IQR.

18. **What is the difference between min-max scaling and standardization?**  
    Min-max scaling maps the training minimum and maximum to zero and one. Standardization subtracts the training mean and divides by its standard deviation.

19. **Why scale inputs for KNN and SVM?**  
    Raw units can dominate distances or margins. Scaling reduces this dependence on feature units.

20. **Why do tree models generally work without scaling?**  
    Trees split based on feature order and threshold comparisons. Rescaling preserves that order.

21. **What is feature engineering?**  
    It means deriving new predictors from existing data, such as spending per active card.

22. **How is division by zero handled?**  
    Undefined ratios become missing and pass through the pipeline’s missing-value strategy.

23. **Why use a signed log transformation?**  
    It compresses long tails while retaining the direction of negative observations.

24. **What is feature selection?**  
    It chooses a subset of predictors to improve efficiency, interpretation or generalization.

25. **How does SelectKBest work?**  
    It scores each variable against the training target and keeps the k variables with the highest scores.

26. **How does RFE work?**  
    It repeatedly fits an estimator and removes the least important features until it reaches the requested count.

27. **How does PCA differ from feature selection?**  
    PCA constructs linear combinations ordered by explained variance. Feature selection keeps a subset of named input variables.

28. **What is the difference between Ridge and Lasso?**  
    Ridge uses an L2 penalty that shrinks coefficients. Lasso uses an L1 penalty that can set coefficients to zero.

29. **Why restrict polynomial regression to a few variables?**  
    Degree-two terms grow quickly with the number of variables. Restricting inputs controls memory and overfitting.

30. **What is bagging?**  
    It trains models on resampled data and aggregates their predictions. Random Forest adds feature randomness to trees.

31. **What is boosting?**  
    It builds learners sequentially, using mistakes or loss gradients from the current prediction to guide the next learner.

32. **Why is XGBoost suitable for tabular data?**  
    It learns nonlinear interactions with trees, builds histograms for efficient splits, and supports regularization and learned missing-value directions.

33. **How does Histogram Gradient Boosting work?**  
    It bins values into discrete ranges, then searches efficiently for tree splits that improve the current loss.

34. **What is cross-validation?**  
    It rotates which fold serves as validation. Every fold fits a fresh model on its remaining training rows.

35. **What does the dummy baseline tell us?**  
    It shows how well a simple mean rank or class-prior prediction works without using predictors.

36. **How do we interpret R²?**  
    It is one minus the model’s squared error divided by the squared error around the observed mean. A negative value indicates poorer performance than that mean reference.

37. **How do MAE and RMSE differ?**  
    Both use rank positions. MAE averages absolute errors and RMSE gives larger errors more weight.

38. **What is Spearman correlation?**  
    It is the Pearson correlation computed on ranks, measuring how well predicted ordering agrees with observed ordering.

39. **What are sensitivity and specificity?**  
    Sensitivity is the true-positive rate. Specificity is the true-negative rate. Multiclass macro averages give each one-vs-rest class equal weight.

40. **What are macro F1 and weighted F1?**  
    Macro F1 averages class F1 scores equally. Weighted F1 weights them by the number of observed records in each class.

41. **What does quadratic weighted kappa capture?**  
    It measures ordered-category agreement, gives distant mistakes a larger penalty, and accounts for chance agreement.

42. **Why sample expensive algorithms?**  
    Some operations grow rapidly with the number of records. Sampling enables controlled comparisons on a typical CPU laptop.

43. **What does a silhouette score measure?**  
    It compares each record’s closeness to its own cluster with its closeness to the nearest alternative cluster.

44. **How does DBSCAN differ from K-Means?**  
    DBSCAN uses neighbourhood density and can label noise. K-Means assigns every record to one of a fixed number of centroids.

45. **How does Apriori prune itemsets?**  
    If an itemset is below the support threshold, every larger set containing it is also below the threshold.

46. **What do support, confidence and lift mean?**  
    Support measures how common a set is, confidence measures how often the consequent occurs with the antecedent, and lift compares that rate with the consequent’s baseline frequency.

47. **Does feature importance imply causation?**  
    It measures how a variable helps a fitted model or how much predictive performance changes when the variable is perturbed. A causal claim requires a separate research design.

48. **How does batch rank differ from the numerical prediction?**  
    Batch rank orders the submitted records only. The numerical prediction uses the 1 to 500,000 reference population scale.
