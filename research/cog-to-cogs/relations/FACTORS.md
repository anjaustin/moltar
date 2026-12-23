# Descriptive accounting for the factorial design

This is a supplementary read of the locked study 19 and 20 measurements. Specified before inspecting the responses. No further inference, selection of inputs or revised pass criterion.

Within each panel and unordered pair of times there are 64 direct bus prompts. They cross six binary factors: exchange the times (`t`), ask last instead of first (`q`), exchange destinations (`a`), reverse the routes in their passage (`r`), reverse the timetable (`s`), or put the timetable passage first (`p`). Compute the effect of each single change on:

* winner identity at the first direct position, including any other token;
* complete direct and complete destination grades (both pass, both fail, and each one-sided success);
* whether the first ID is correct on both ends, and how often it changes when the required ID stays fixed;
* the K-minus-M score difference. State the number of exact ties and the mean absolute change.

Use the full truth table to separate variation in the score from variation aligned with the task. Define `z_B(x) = (−1)^(sum of bits in subset B)` and `c_B = mean(z_B(x) d(x))` for margin `d`. These 64 orthogonal columns give an exact expansion on the 64 observations. Check the inverse and the sum of squares identity with rational arithmetic. Report all terms including the mean. The sign column required for K first versus M first, taking the request into account, is `z_{t,q}`. A positive coefficient means the *average* margin favors the correct side. Its squared share of nonconstant variation measures alignment on this balanced design. Other terms can support or overwhelm the choice in individual cases. No regression, representational claim, fitted decision boundary or inference about another distribution. In particular the factor with the largest isolated effect need not be the cause of a correct or incorrect decision.
