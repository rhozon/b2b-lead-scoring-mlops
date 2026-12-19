# Literature and gap check

Searches run on 17 December 2026.

## Queries

| Engine | Query (plain language) |
|---|---|
| Consensus | B2B lead scoring with machine learning |
| Consensus | monitoring with delayed labels; performance estimation without labels |
| Consensus | feedback loop, selective labels and uplift in sales prioritization |
| Consensus | uplift modeling versus response propensity for prioritizing B2B sales leads, randomized |
| Scholar Gateway | propensity-based against uplift-based targeting of B2B leads or accounts under limited sales capacity, against a randomized holdout or known truth |
| Scholar Gateway | monitoring a deployed model when labels arrive late: performance estimation without labels, harmful against benign shift |
| Scholar Gateway | feedback loops: retraining on outcomes shaped by the model's own decisions, selective labels, value of exploration |
| Crossref | DOI check of every reference below; DOI search for the items whose DOI was unknown |

## What exists

- **B2B lead scoring on real CRM data, predictive only.**
  - González-Flores, Rubiano-Moreno and Sosa-Gómez (2025): CRM extract of a B2B software firm (16,600 records after cleaning), 15 classifiers, gradient boosting best on accuracy. No causal estimate of the sales contact; the authors note the outcomes of the deployed model were not yet observed. Full text read.
  - Wu, Andreev and Benyoucef (2026): PRISM, clustering on firmographics before supervised ranking, validated in three B2B service industries. Predictive. Abstract read (publisher page refused automated access).
- **Uplift for B2B sales revenue.** Guduguntla et al. (2026): value-aware revenue uplift model for B2B sales with a zero-inflated revenue loss, a public-benchmark comparison and a 4-month production A/B test. It targets uplift, but does not study the feedback loop, the holdout design or monitoring with delayed labels. Abstract read.
- **Response against incremental response in marketing.** Arevalillo (2024) compares response, incremental response and rate-sensitivity models for targeting; Cai (2024) proposes a response model built for later target selection. Both are consumer marketing, not capacity-limited sales routing. Found in Scholar Gateway; abstracts read.
- **Uplift reviews and learners.** Devriendt, Moldovan and Verbeke (2018); Künzel et al. (2019) for T- and X-learners; Kennedy (2023) for the DR-learner; Athey, Tibshirani and Wager (2019) for generalized random forests.
- **A non-randomized "treatment" in Bank Marketing.** Tham (2026) uses the UCI Bank Marketing subset and treats the contact channel (cellular against telephone) as the treatment, operationalized from the recorded `contact` variable, which was not randomized. This case does not estimate any effect on Bank Marketing for that reason. Abstract read.
- **Monitoring without fresh labels.**
  - Kivimäki et al. (2025): average confidence is an unbiased and consistent estimator of accuracy under general assumptions (a calibrated model); compared with other estimators under covariate shift on synthetic data, with case-dependent results. Abstract read.
  - Podkopaev and Ramdas (2022): sequential test that raises an alarm when the risk on the target exceeds the source risk plus a tolerance, with time-uniform confidence sequences; it works with labels revealed in delayed batches and is built to ignore benign shifts. Full text read.
  - Rabanser, Günnemann and Lipton (2019): input-shift detectors flag shifts regardless of harm.
  - Methods used by the monitors: Howard et al. (2021), the time-uniform confidence sequence behind M5; Benjamini and Hochberg (1995), across M1's features; Hanley and McNeil (1982), the standard error of an AUC in M6.
- **Feedback and delay.** Lakkaraju et al. (2017), selective labels; Perdomo et al. (2020), performative prediction; Chapelle (2014), delayed feedback in conversion modeling.
- **Experiments and production.** Deng et al. (2013), CUPED; Johari et al. (2022), always-valid inference; Breck et al. (2017), ML test score; Kreuzberger, Kühl and Hirschl (2023), MLOps architecture; Morris, White and Crowther (2019), ADEMP simulation design; Moro, Cortez and Rita (2014), Bank Marketing.

## Read but not cited

- Prasad (2026), International Journal of Sustainability and Innovation in Engineering, doi:10.56830/ijsie202622. The abstract states that of 22 direct B2B sources only 2 present randomized evidence of economic effect and none assesses the integrated system, and it names propensity against uplift targeting in a randomized B2B deployment as future work. The full text could not be read and the page does not state peer review, so it is not cited on the page.
- Kanangotu Puthukkudi (2026), SSRN systematic review of predictive lead scoring 2018-2025, doi:10.2139/ssrn.7151498. The SSRN page refused access; not read, not cited.
- Gutierrez and Gérardy (2017, PMLR 67) and Sculley et al. (2015, NeurIPS) have no DOI and are not cited.

## Gap

No work found in this search evaluates the whole chain against a known truth and in incremental pipeline: lead and account scoring, routing under a weekly capacity, a randomized holdout, retraining on data the rule itself produced, and monitoring with delayed labels. Guduguntla et al. (2026) is the closest, on uplift targeting for B2B sales with a production A/B test, without the loop or the monitoring. The gap is one of integration and evaluation, not of a new method, and is stated as "not found in this search".

## Verified references (DOI checked on Crossref or DataCite, 17/12/2026; the three monitor methods on 19/12/2026)

- Athey, S., Tibshirani, J. and Wager, S. (2019). Generalized random forests. Annals of Statistics, 47(2). doi:10.1214/18-AOS1709
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society Series B, 57(1). doi:10.1111/j.2517-6161.1995.tb02031.x
- Breck, E., Cai, S., Nielsen, E., Salib, M. and Sculley, D. (2017). The ML test score: a rubric for ML production readiness and technical debt reduction. IEEE Big Data. doi:10.1109/BigData.2017.8258038
- Chapelle, O. (2014). Modeling delayed feedback in display advertising. KDD. doi:10.1145/2623330.2623634
- Deng, A., Xu, Y., Kohavi, R. and Walker, T. (2013). Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. WSDM. doi:10.1145/2433396.2433413
- Devriendt, F., Moldovan, D. and Verbeke, W. (2018). A literature survey and experimental evaluation of the state-of-the-art in uplift modeling. Big Data, 6(1). doi:10.1089/big.2017.0104
- González-Flores, L., Rubiano-Moreno, J. and Sosa-Gómez, G. (2025). The relevance of lead prioritization: a B2B lead scoring model based on machine learning. Frontiers in Artificial Intelligence, 8. doi:10.3389/frai.2025.1554325
- Guduguntla, V., Das, D. and Soni, K. (2026). VALOR: value-aware revenue uplift modeling with treatment-gated representation for B2B sales. Lecture Notes in Computer Science. doi:10.1007/978-3-032-37685-5_15
- Hanley, J. A. and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology, 143(1). doi:10.1148/radiology.143.1.7063747
- Howard, S. R., Ramdas, A., McAuliffe, J. and Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. Annals of Statistics, 49(2). doi:10.1214/20-AOS1991
- Johari, R., Koomen, P., Pekelis, L. and Walsh, D. (2022). Always valid inference: continuous monitoring of A/B tests. Operations Research, 70(3). doi:10.1287/opre.2021.2135
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. Electronic Journal of Statistics, 17(2). doi:10.1214/23-EJS2157
- Kivimäki, J., Nurminen, J. K., Białek, J. and Kuberski, W. (2025). Confidence-based estimators for predictive performance in model monitoring. Journal of Artificial Intelligence Research, 82. doi:10.1613/jair.1.16709
- Kreuzberger, D., Kühl, N. and Hirschl, S. (2023). Machine learning operations (MLOps): overview, definition, and architecture. IEEE Access, 11. doi:10.1109/ACCESS.2023.3262138
- Künzel, S. R., Sekhon, J. S., Bickel, P. J. and Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. PNAS, 116(10). doi:10.1073/pnas.1804597116
- Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J. and Mullainathan, S. (2017). The selective labels problem. KDD. doi:10.1145/3097983.3098066
- Moro, S., Cortez, P. and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62. doi:10.1016/j.dss.2014.03.001
- Morris, T. P., White, I. R. and Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. Statistics in Medicine, 38(11). doi:10.1002/sim.8086
- Perdomo, J., Zrnic, T., Mendler-Dünner, C. and Hardt, M. (2020). Performative prediction. ICML. doi:10.48550/arXiv.2002.06673
- Podkopaev, A. and Ramdas, A. (2022). Tracking the risk of a deployed model and detecting harmful distribution shifts. ICLR. doi:10.48550/arXiv.2110.06177
- Rabanser, S., Günnemann, S. and Lipton, Z. C. (2019). Failing loudly: an empirical study of methods for detecting dataset shift. NeurIPS. doi:10.48550/arXiv.1810.11953
- Wu, M., Andreev, P. and Benyoucef, M. (2026). Profiling before scoring: a two-stage predictive model for B2B lead prioritization. Journal of Personal Selling & Sales Management, 46(3). doi:10.1080/08853134.2026.2633231
- Data: Moro, S., Rita, P. and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository, CC BY 4.0. doi:10.24432/C5K306
- Data: U.S. Census Bureau (2025). Statistics of U.S. Businesses, 2022. https://www.census.gov/programs-surveys/susb.html (public domain, no DOI)

Conference papers without a proceedings DOI are cited with their arXiv DOI.
