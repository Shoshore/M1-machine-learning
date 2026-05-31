#% Imports

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typst


#% Constants

LIGHT_GREEN  = "#d0fbcf"
GREEN        = "#98fb98"
LIGHT_PURPLE = "#e6c2e2"
PURPLE       = "#dda0dd"
LIGHT_ORANGE = "#f9ebc1"
ORANGE       = "#f2d082"
LIGHT_BLUE   = "#bbe0f1"
BLUE         = "#87ceeb"

TRUE_COLOR = GREEN
FALSE_COLOR = PURPLE


#% Data structures


class SensitivitySpecificityScores:
    # The proportion of positive/negative predictions by the model
    prediction_positives: np.float64
    prediction_negatives: np.float64
    # The proportion of positive/negative values in the dataset
    real_positives: np.float64
    real_negatives: np.float64

    # Correct and incorrect prediction proportions by the model
    true_positives: np.float64
    true_negatives: np.float64
    false_negatives: np.float64
    false_positives: np.float64

    # Proportions of positive/negative values in the dataset that are correctly predicted
    true_positive_rate: np.float64
    true_negative_rate: np.float64
    # Proportion of positive/negative values in the dataset that are incorrectly predicted
    false_positive_rate: np.float64
    false_negative_rate: np.float64

    prevalence: np.float64 # The same as real_positives

    # The proportion of correct predictions
    accuracy: np.float64
    # Average of the True Positive Rate and the True Negative Rate
    # Gives a score for accuracy when the classes are imbalanced
    balanced_accuracy: np.float64

    # The proportion of positive/negative predictions that are correct
    positive_predictive_value: np.float64
    negative_predictive_value: np.float64
    # The proportion of positive/negative predictions that are incorrect
    false_discovery_rate: np.float64
    false_omission_rate: np.float64

    # A score of how much a positive/negative result would impact the probability of being positive/negative
    # For the PLR values below 1 decrease the probability (meaning that we have a bad predictor), and values above 1 increase it.
    # The exact opposite is true for the NLR.
    positive_likelihood_ratio: np.float64
    negative_likelihood_ratio: np.float64
    # This is the ratio of PLR and NLR. It measures the effectiveness of the prediction. A value greater than one is good, a value less than one is not.
    # Often the log of this measure is used as it can be normally distributed.
    diagnostic_odds_ratio: np.float64

    # Measures predictive performance. It takes into account both the Postive Predictive Value and the True Positive Rate.
    # If F1 = 0 either the PPV or the TPR is zero. If F1 = 1 the model is always correct in predicting the provided class.
    f1_score: np.float64
    # A measure of how close the result of clustering algorithms are. This is probably not needed.
    fowlkes_mallows_index: np.float64
    # Indicates how correlated the classification results are with the real values. This is also called the Phi Coefficient.
    matthews_correlation_coefficient: np.float64
    # Indicates how the predicted positive results match with the positives results in the dataset.
    # 0 means that there are no true positives, 1 means that all positive points are predicted as positive.
    jaccard_index: np.float64

    # A score telling the probability of a prediction being informed in relation to what is to be predicted (compared to random chance).
    informedness: np.float64
    # A score telling the probability of a prediction being a marker of what is to be predicted (compared to random chance).
    markedness: np.float64
    # idk, but it sounds smart: https://doi.org/10.1371/journal.pone.0240215. We probably do not need this one
    prevalence_threshold: np.float64


    def __init__(self, p_predicted: np.array, p_real: np.array):
        size = np.float64(len(p_predicted))
        self.prediction_positives  = np.float64(p_predicted.sum() / size)
        self.prediction_negatives  = np.float64(1.0 - self.prediction_positives)
        self.real_positives = np.float64(p_real.sum() / size)
        self.real_negatives = np.float64(1.0 - self.real_positives)

        self.true_positives  = np.float64(np.logical_and(p_predicted, p_real).sum() / size)
        self.true_negatives  = np.float64(np.logical_and(np.logical_not(p_predicted), np.logical_not(p_real)).sum() / size)
        self.false_positives = np.float64(self.prediction_positives - self.true_positives)
        self.false_negatives = np.float64(self.prediction_negatives - self.true_negatives)

        self.true_positive_rate  = self.true_positives / self.real_positives
        self.false_positive_rate = self.false_positives / self.real_negatives
        self.false_negative_rate = 1.0 - self.true_positive_rate
        self.true_negative_rate  = 1.0 - self.false_positive_rate

        self.prevalence = self.real_positives
        self.accuracy   = self.true_positives + self.true_negatives
        self.balanced_accuracy = (self.true_positive_rate + self.true_negative_rate) / 2.0

        self.positive_predictive_value = self.true_positives / self.prediction_positives
        self.false_omission_rate       = self.false_negatives / self.prediction_negatives
        self.false_discovery_rate      = 1.0 - self.positive_predictive_value
        self.negative_predictive_value = 1.0 - self.false_omission_rate

        self.positive_likelihood_ratio = self.true_positive_rate / self.false_positive_rate
        self.negative_likelihood_ratio = self.false_negative_rate / self.true_negative_rate
        self.diagnostic_odds_ratio = self.positive_likelihood_ratio / self.negative_likelihood_ratio

        self.informedness = self.true_positive_rate + self.true_negative_rate - 1.0
        self.markedness = self.positive_predictive_value + self.negative_predictive_value - 1.0

        self.f1_score = 2.0 * self.true_positives / (2.0 * self.true_positives + self.false_positives + self.false_negatives)
        self.fowlkes_mallows_index = np.sqrt(self.positive_predictive_value * self.true_positive_rate)
        self.matthews_correlation_coefficient = np.sqrt(self.true_positive_rate * self.true_negative_rate * self.positive_predictive_value * self.negative_predictive_value) - np.sqrt(self.false_negative_rate * self.false_positive_rate * self.false_omission_rate * self.false_discovery_rate)
        self.jaccard_index = self.true_positives / (self.true_positives + self.false_negatives + self.false_positives)

        self.prevalence_threshold = (np.sqrt(self.true_positive_rate * self.false_positive_rate) - self.false_positive_rate) / (self.true_positive_rate - self.false_positive_rate)
    

    def __str__(self) -> str:
        return (
f"""
Prediction Positives: {self.prediction_positives}
Prediction Nefatives: {self.prediction_negatives}
Real Positives: {self.real_positives}
Real Nefatives: {self.real_negatives}

True Positives (TP): {self.true_positives}
True Negatives (TN): {self.true_negatives}
False Negatives (FN): {self.false_negatives}
False Positives (FP): {self.false_positives}

Prevalence: {self.prevalence}
Accuracy (ACC): {self.accuracy}
Balanced Accuracy (BA): {self.balanced_accuracy}

Positive Predictive Value (PPV): {self.positive_predictive_value}
False Omission Rate (FOR): {self.false_omission_rate}
False Discovery Rate (FDR): {self.false_discovery_rate}
Negative Predictive Value (NPV): {self.negative_predictive_value}

Positive Likelihood Ratio (LR+): {self.positive_likelihood_ratio}
Negative Likelihood Ratio (LR-): {self.negative_likelihood_ratio}

Diagnostic Odds Ratio (DOR): {self.diagnostic_odds_ratio}

F1 score: {self.f1_score}
Fowlkes Mallows Index (MK): {self.fowlkes_mallows_index}
Matthews Correlation Coefficient (MCC): {self.matthews_correlation_coefficient}
Threat Score (TS): {self.jaccard_index}

Informedness: {self.informedness}
Markedness: {self.markedness}
Prevalence Threshold (PT): {self.prevalence_threshold}
"""
        )


class MulticlassSeSpScores:

    f1_score: float

    def __init__(self, p_sesps: list[SensitivitySpecificityScores]):
        self.f1_score = 0.0
        for sesp in p_sesps:
            self.f1_score += sesp.f1_score
        self.f1_score /= len(p_sesps)


#% Functions


def plot_sensitivity_specificity(p_sesp: SensitivitySpecificityScores):
    # Calc values
    p = p_sesp.prediction_positives
    n = p_sesp.prediction_negatives

    h = np.sqrt(p_sesp.false_positives + p_sesp.false_negatives)

    alpha = p_sesp.false_positives / h
    beta = p_sesp.false_negatives / h

    if p - alpha < 0.0:
        h = (alpha / p) * h
        alpha = p
        beta = p_sesp.false_negatives / h

    if p + beta > 1.0:
        h = (beta / n) * h
        alpha = p_sesp.false_positives / h
        beta = n

    start_h = 0.5 * (1.0 - h)
    start_w = p - alpha
    end_h = start_h + h
    end_w = start_w + alpha + beta

    # Setup figure
    fig, ax = plt.subplots()

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect('equal', 'box')
    ax.axis("off")

    # Draw figure
    ax.add_patch(mpatches.Rectangle(
        (0.0, 0.0), p, 1.0,
        facecolor = TRUE_COLOR,
        edgecolor = "#4f3e3a",
        clip_on = False,
    ))
    ax.add_patch(mpatches.Rectangle(
        (p, 0.0), n, 1.0,
        facecolor = FALSE_COLOR,
        edgecolor = "#4f3e3a",
        clip_on = False,
    ))

    ax.add_patch(mpatches.Rectangle(
        (start_w, start_h), alpha, h,
        facecolor = FALSE_COLOR,
        edgecolor = "#4f3e3a",
        hatch = "/",
    ))
    ax.add_patch(mpatches.Rectangle(
        (p, start_h), beta, h,
        facecolor = TRUE_COLOR,
        edgecolor = "#4f3e3a",
        hatch = "/",
    ))
    ax.plot([start_w, start_w, end_w, end_w, start_w], [start_h, end_h, end_h, start_h, start_h], color = "#4f3e3a")
    ax.plot([p, p], [0.0, 1.03], color = "black", linewidth = 3, clip_on = False)
    ax.text(0.01, 1.01, "Positive predictions")
    ax.text(0.99, 1.01, "Negative predictions", horizontalalignment = "right")
    ax.legend(
        [
            mpatches.Patch(edgecolor = "black", facecolor = TRUE_COLOR),
            mpatches.Patch(edgecolor = "black", facecolor = FALSE_COLOR),
            mpatches.Patch(edgecolor = "black", facecolor = "#ffffff", hatch = "//"),
        ],
        [
            "Positives in dataset",
            "Negatives in dataset",
            "Incorrect Predictions",
        ],
        fancybox = False,
        loc = (1.06, 0.05),
    )
    ax.text(0.01, -0.01, f"True positives: {p_sesp.true_positives * 100:.2f}%\nFalse positives: {p_sesp.false_positives * 100:.2f}%", verticalalignment = "top")
    ax.text(0.99, -0.01, f"True negatives: {p_sesp.false_positives * 100:.2f}%\nFalse negatives: {p_sesp.false_negatives * 100:.2f}%", verticalalignment = "top", horizontalalignment = "right")
    
    return (fig, ax)


def get_sensitivity_specificity_table(p_sesp: SensitivitySpecificityScores):
    return typst.compile(
        str.encode(f"""
            #let light_green = rgb("{LIGHT_GREEN[1:]}")
            #let green = rgb("{GREEN[1:]}")
            #let light_purple = rgb("{LIGHT_PURPLE[1:]}")
            #let purple = rgb("{PURPLE[1:]}")
            #let light_orange = rgb("{LIGHT_ORANGE[1:]}")
            #let orange = rgb("{ORANGE[1:]}")
            #let light_blue = rgb("{LIGHT_BLUE[1:]}")
            #let blue = rgb("{BLUE[1:]}")

            #set page(paper: "a6", flipped: true, margin: 1pt)
            #let checker_pattern(colors) = {{
             let size = colors.len()
             return (x, y) => colors.at(calc.rem((x + y), size))
            }}

            #show table.cell: it => align(center + horizon, it)
    
            #align(horizon, table(
             columns: 5,
             stroke: none,
             column-gutter: (2pt, 0pt, 2pt, 0pt),
             row-gutter: (2pt, 0pt, 2pt, 0pt, 2pt),
             fill: (x, y) => {{
              if ((x, y) in ((2, 0), (0, 2), (4, 1), (3, 2), (1, 4), (2, 3))) {{ return light_purple }}
              if ((x, y) in ((1, 2), (2, 1))) {{ return purple }}
              if ((x, y) in ((1, 0), (0, 1), (3, 1), (4, 2), (1, 3), (2, 4))) {{ return light_green }}
              if ((x, y) in ((1, 1), (2, 2))) {{ return green }}
              if ((x, y) in ((3, 3),)) {{ return light_blue }}
              if ((x, y) in ((4, 3), (3, 4), (0, 3), (0, 5))) {{ return blue }}
              if ((x, y) in ((0, 0), (3, 5), (4, 5))) {{ return white }}
              if (((x, y) in ((0, 4),))) {{ return orange }}
              checker_pattern((light_orange, orange))(x, y)
             }},

             [],
             [Predicted Positives: {p_sesp.prediction_positives * 100:.2f}%],
             [Predicted Negatives: {p_sesp.prediction_negatives * 100:.2f}%],
             [Informedness: {p_sesp.informedness:.2f}],
             [Markedness: {p_sesp.markedness:.2f}],

             [Actual Positives: {p_sesp.real_positives * 100:.2f}%],
             [True Positives: {p_sesp.true_positives * 100:.2f}%],
             [False Negatives: {p_sesp.false_negatives * 100:.2f}%],
             [True Positive Rate: {p_sesp.true_positive_rate * 100:.2f}%],
             [False Negative Rate: {p_sesp.false_negative_rate * 100:.2f}%],

             [Actual Negatives: {p_sesp.real_negatives * 100:.2f}%],
             [False Positives: {p_sesp.false_positives * 100:.2f}%],
             [True Negatives: {p_sesp.true_negatives * 100:.2f}%],
             [False Positive Rate: {p_sesp.false_positive_rate * 100:.2f}%],
             [True Negative Rate: {p_sesp.true_negative_rate * 100:.2f}%],

             [Prevalence: {p_sesp.prevalence * 100:.2f}%],
             [Positive Predictive Value: {p_sesp.positive_predictive_value * 100:.2f}%],
             [False Omission Rate: {p_sesp.false_omission_rate * 100:.2f}%],
             [Positive Likelihood Ratio: {p_sesp.positive_likelihood_ratio:.2f}],
             [Negative Likelihood Ratio: {p_sesp.negative_likelihood_ratio:.2f}],

             [$F_1$ score: {p_sesp.f1_score:.2f}],
             [False Discovery Rate: {p_sesp.false_discovery_rate * 100:.2f}%],
             [Negative Predictive Value: {p_sesp.negative_predictive_value * 100:.2f}%],
             [Diagnostic Odds Ratio: {p_sesp.diagnostic_odds_ratio:.2f}],
             [Jaccard Index: {p_sesp.jaccard_index:.2f}],

             [Phi Coefficient: {p_sesp.matthews_correlation_coefficient:.2f}],
             [Accuracy: {p_sesp.accuracy:.2f}],
             [Balanced Accuracy: {p_sesp.balanced_accuracy:.2f}],
            ))
        """),
        format = "svg",
    )


def plot_proportions(p_class_names: list[str], p_true_proportions: list[float]):
    class_count: int = len(p_class_names)
    
    fig, ax = plt.subplots()
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Representation of each class in the dataset")

    ax.bar(
        p_class_names,
        [1] * class_count,
        0.4,
        color = FALSE_COLOR,
        label = "False",
    )
    ax.bar(
        p_class_names,
        p_true_proportions,
        0.4,
        color = TRUE_COLOR,
        label = "True",
    )

    ax.legend()

    return (fig, ax)


def plot_train_test_sesp(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores, **kwargs):
    if "axis" in kwargs:
        ax = kwargs["axis"]
    else:
        fig, ax = plt.subplots(figsize = (2, 8))
    ax.set_ylim(0.0, 1.0)
    
    ax.bar( # False positives
        ["train", "test"],
        [1.0, 1.0],
        1.0,
        color = FALSE_COLOR,
        hatch = "/",
        align = "center",
    )
    train = 1.0 - p_train.false_positives
    test = 1.0 - p_test.false_positives

    # Separators
    ax.plot([-0.5, 0.5], [train, train], color = "black")
    ax.plot([0.5, 1.5], [test, test], color = "black")

    ax.bar( # True negatives
        ["train", "test"],
        [train, test],
        1.0,
        color = FALSE_COLOR,
        align = "center",
    )
    train -= p_train.true_negatives
    test -= p_test.true_negatives

    # Separators
    ax.plot([-0.5, 0.5], [train, train], color = "black")
    ax.plot([0.5, 1.5], [test, test], color = "black")

    ax.bar( # True positives
        ["train", "test"],
        [train, test],
        1.0,
        color = TRUE_COLOR,
        align = "center",
    )
    train -= p_train.true_positives
    test -= p_test.true_positives

    # Separators
    ax.plot([-0.5, 0.5], [train, train], color = "black")
    ax.plot([0.5, 1.5], [test, test], color = "black")

    ax.bar( # false negatives
        ["train", "test"],
        [train, test],
        1.0,
        color = TRUE_COLOR,
        hatch = "/",
        align = "center",
    )
    ax.plot([0.5, 0.5], [0.0, 1.0], color = "black", linewidth = 2)

    ax.legend(
        [
            mpatches.Patch(edgecolor = "black", facecolor = TRUE_COLOR),
            mpatches.Patch(edgecolor = "black", facecolor = FALSE_COLOR),
            mpatches.Patch(edgecolor = "black", facecolor = "#ffffff", hatch = "//"),
        ],
        [
            "Positives in dataset",
            "Negatives in dataset",
            "Incorrect Predictions",
        ],
        fancybox = False,
        loc = (0.0, -0.16),
    )
    ax.set_title("True/False positive/negatives\ncomparison")

    if not "axis" in kwargs:
        return fig, ax


def plot_binary_comparison(p_a: float, p_b: float, p_a_name: str, p_b_name: str, p_range: (float, float) = (0.0, 1.0), **kwargs):
    if "axis" in kwargs:
        ax = kwargs["axis"]
    else:
        fig, ax = plt.subplots(figsize = (2, 8))
    ax.set_ylim(p_range[0], p_range[1])

    ax.bar(
        [p_a_name, p_b_name],
        [p_a - p_range[0], p_b - p_range[0]],
        1.0,
        color = BLUE,
        align = "center",
        bottom = p_range[0],
    )
    ax.plot([0.5, 0.5], [p_range[0], p_range[1]], color = "black", linewidth = 2)

    if not "axis" in kwargs:
        return fig, ax


def plot_train_test_accuracy(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores, **kwargs):
    if not "axis" in kwargs:
        fig, ax = plot_binary_comparison(p_train.accuracy, p_test.accuracy, "train", "test", **kwargs)
        ax.set_title("Accuracy comparison")
        return fig, ax
    else:
        plot_binary_comparison(p_train.accuracy, p_test.accuracy, "train", "test", **kwargs)
        kwargs["axis"].set_title("Accuracy comparison")


def plot_train_test_balanced_accuracy(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores, **kwargs):
    if not "axis" in kwargs:
        fig, ax = plot_binary_comparison(p_train.balanced_accuracy, p_test.balanced_accuracy, "train", "test", **kwargs)
        ax.set_title("Balanced accuracy\ncomparison")
        return fig, ax
    else:
        plot_binary_comparison(p_train.balanced_accuracy, p_test.balanced_accuracy, "train", "test", **kwargs)
        kwargs["axis"].set_title("Balanced accuracy\ncomparison")


def plot_train_test_f1(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores, **kwargs):
    if not "axis" in kwargs:
        fig, ax = plot_binary_comparison(p_train.f1_score, p_test.f1_score, "train", "test", **kwargs)
        ax.set_title("F1 score comparison")
        return fig, ax
    else:
        plot_binary_comparison(p_train.f1_score, p_test.f1_score, "train", "test", **kwargs)
        kwargs["axis"].set_title("F1 score comparison")


def plot_train_test_correlation(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores, **kwargs):
    if not "axis" in kwargs:
        fig, ax = plot_binary_comparison(np.abs(p_train.matthews_correlation_coefficient), np.abs(p_test.matthews_correlation_coefficient), "train", "test", **kwargs)
        ax.set_title("Phi correlation comparison")
        return fig, ax
    else:
        plot_binary_comparison(np.abs(p_train.matthews_correlation_coefficient), np.abs(p_test.matthews_correlation_coefficient), "train", "test", **kwargs)
        kwargs["axis"].set_title("Phi correlation comparison\n(absolute value)")


def plot_train_test_comparison(p_train: SensitivitySpecificityScores, p_test: SensitivitySpecificityScores):
    fig, axs = plt.subplots(nrows = 1, ncols = 5, figsize = (15, 8))

    plot_train_test_sesp(p_train, p_test, axis = axs[0])
    plot_train_test_accuracy(p_train, p_test, axis = axs[1])
    plot_train_test_balanced_accuracy(p_train, p_test, axis = axs[2])
    plot_train_test_f1(p_train, p_test, axis = axs[3])
    plot_train_test_correlation(p_train, p_test, axis = axs[4])

    return fig, axs


# TODO: multiclass visu ?


#% Tests


# Generate a random binary dataset
def random_binary(p_rng, p_probability: float, size: int) -> np.array:
    return p_rng.random(size = size) < p_probability


# Tweak truth datasets randomly to generate testing data
def random_tweak(p_rng, p_binary: np.array, p_positive_errors: float, p_negative_errors: float) -> np.array:
    positive_mod = np.logical_and(p_binary, random_binary(p_rng, p_positive_errors, len(p_binary)))
    negative_mod = np.logical_and(np.logical_not(p_binary), random_binary(p_rng, p_negative_errors, len(p_binary)))
    return np.logical_or(np.logical_xor(p_binary, positive_mod), negative_mod)


def visualization_main() -> None:
    rng = np.random.default_rng()

    real_train = random_binary(rng, 0.3, 47 * 8)
    real_test = random_binary(rng, 0.32, 47 * 2)

    predicted_train = random_tweak(rng, real_train, 0.15, 0.1)
    predicted_test = random_tweak(rng, real_test, 0.2, 0.6)

    train = SensitivitySpecificityScores(predicted_train, real_train)
    test = SensitivitySpecificityScores(predicted_test, real_test)

    ## Test difference between train/test
    # fig, ax = plot_train_test_comparison(train, test)
    # plt.show()

    ## Test for sesp table
    svg = get_sensitivity_specificity_table(train)
    with open("output.svg", "w") as f:
        f.write(svg.decode())

    ## Test for sesp graph
    # fig, ax = plot_sensitivity_specificity(train)
    # plt.show()


if __name__ == "__main__":
    visualization_main()
