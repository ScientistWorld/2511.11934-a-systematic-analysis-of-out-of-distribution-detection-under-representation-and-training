# Problem Definition

## Research Question

Can an image classifier attach a reliable confidence score to each prediction, so that failures are ranked behind correct in-distribution predictions? The same scoring interface must serve two failure sources: ordinary misclassifications of in-distribution (CIFAR-10) test images, and out-of-distribution inputs from datasets outside CIFAR-10's label space, at two levels of shift severity.

This gym scores three settings on the complete public test sets:

- **ID failure detection** — rank misclassified CIFAR-10 test images behind correctly classified ones.
- **Near-OOD detection** — rank CIFAR-100 test images (semantically close natural images) behind correctly classified CIFAR-10 test images.
- **Mid-OOD detection** — rank SVHN test images (a stronger domain shift) behind correctly classified CIFAR-10 test images.

The paper groups OOD datasets into near / mid / far regimes by CLIP-embedding distance to CIFAR-10; CIFAR-100 is near and SVHN is mid in that grouping.

## Why It Matters

High-confidence mistakes ("silent failures") are a safety problem for deployed classifiers. A useful confidence score lets a system reject likely failures before they reach downstream decisions, and it has to keep working as the source of failure changes from ordinary in-distribution errors to close semantic neighbours to obvious domain shifts. Scores that are strong in one regime are often weak in another.

## Success Criteria

A better solution produces confidence scores with lower area under the (generalized) risk-coverage curve and higher OOD AUROC in all three settings, while keeping the CIFAR-10 classifier at least as accurate. It must respect the benchmark's constraints: CIFAR-10 is the only training data, nothing is trained, fitted or tuned on OOD images, the classifier family and scale stay comparable to a VGG-13 trained from scratch, and results are averaged over at least three independently trained runs. See `briefing/evaluation.md` for the exact measurement and `scoring/CONSTRAINTS.md` for the rules.
