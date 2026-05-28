# Evaluation Targets

## Primary: cifar10_id_failure

Tests whether confidence scores identify ordinary CIFAR-10 test-set misclassifications before they are accepted.

- **Metric**: `augrc` (lower is better)
- **Run**: evaluate confidence rankings on CIFAR-10 test predictions, treating incorrect predictions as failures and correct predictions as accepted successes.

## Primary: cifar10_near_ood

Tests whether confidence scores separate CIFAR-10 test images from a semantically close OOD dataset.

- **Metric**: `best_augrc` on CIFAR-100 near-OOD examples (lower is better)
- **Run**: evaluate CIFAR-100 against correctly classified CIFAR-10 test images; CIFAR-10 misclassifications are evaluated by the ID failure target.

## Primary: cifar10_mid_ood

Tests whether confidence scores remain useful under intermediate OOD shifts.

- **Metric**: `best_augrc` on SVHN mid-OOD examples (lower is better)
- **Run**: evaluate SVHN against correctly classified CIFAR-10 test images; CIFAR-10 misclassifications are evaluated by the ID failure target.

## Ablation: projection_filtering_ablation

Tests whether the filtering variant improves confidence ranking relative to the corresponding unfiltered score in the compact CIFAR-10 mid-OOD benchmark.

- **Metric**: `mean_selected_delta` (higher is better; positive means filtering reduced AUGRC for the selected CTMmean detector)
- **Run**: evaluate the same selected detector family with and without projection filtering on the compact CIFAR-10 near/mid OOD settings and report unfiltered minus filtered AUGRC. Additional detector deltas are reported as diagnostics, not as the primary target.
