
import matplotlib.pyplot as plt


def plot_with_context(
    train_y,
    test_y,
    pred_y,
    test_days: int,
    title: str,
):
    """
    Unified context plotting:
      - Shows last (test_days * 3) points of train + full test period.
      - Works with pandas Series or numpy arrays.

    Inputs:
      train_y: training target (Series/array)
      test_y : test target (Series/array)
      pred_y : predictions for test (Series/array)
      test_days: forecast horizon (e.g., 30)
      title: plot title
    """

    # Convert to arrays for slicing
    train_vals = train_y.values if hasattr(train_y, "values") else train_y
    test_vals = test_y.values if hasattr(test_y, "values") else test_y
    pred_vals = pred_y.values if hasattr(pred_y, "values") else pred_y

    # Context window = 3x forecast horizon
    context = test_days * 3
    context = min(context, len(train_vals))

    # Build x-axis as simple sequential index (works for ML arrays)
    # We'll place:
    #   train context indices: 0..context-1
    #   test indices: context..context+len(test)-1
    x_train = list(range(context))
    x_test = list(range(context, context + len(test_vals)))

    train_context_vals = train_vals[-context:]

    plt.figure(figsize=(12, 5))
    plt.plot(x_train, train_context_vals, label=f"Train (last {context})")
    plt.plot(x_test, test_vals, label="Actual (test)")
    plt.plot(x_test, pred_vals, label="Predicted (test)")
    plt.title(f"{title} | Context={context} (test_days*3), Test={len(test_vals)}")
    plt.legend()
    plt.show()