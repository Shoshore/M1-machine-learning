import pandas as pd
import numpy as np
import sklearn.preprocessing as sk_preproc
import string
import re

import nltk
from nltk.corpus import stopwords
from nltk.util import ngrams
nltk.download('stopwords')

import spacy
from spacy.cli import download

try:
    lem = spacy.load("en_core_web_sm")
except OSError:
    download("en_core_web_sm")
    lem = spacy.load("en_core_web_sm")
lem = spacy.load("en_core_web_sm")


# ====================
# == Text functions ==
# ====================


def filter_str(s: str, f: callable) -> str:
    return "".join(list(filter(f, s)))

filter_punctuation = lambda s: filter_str(s, lambda x: not x in string.punctuation)
text_or_whitespace = string.whitespace + string.ascii_lowercase + string.ascii_uppercase + "_"
filter_text = lambda s: filter_str(s, lambda x: x in text_or_whitespace)

split_words = lambda s: filter_text(s).split()


# ===================
# == Preprocessors ==
# ===================


class DataPreprocessor:

    # Fits the preprocessor to some training set
    def fit(self, p_training_set: pd.DataFrame) -> None: pass

    # Apply the preprocessor step to some data set.
    # @returns the full dataframe with the modified values
    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame: pass


class OrdinalEncodingPreprocessor(DataPreprocessor):
    m_column: str
    m_labels: dict[str, float]

    def __init__(self, p_column: str, p_labels: list[str], p_normalized = False):
        self.m_column = p_column
        self.m_labels = {}

        norm_factor = 1.0
        if p_normalized:
            norm_factor = 1.0 / len(p_labels)

        for (i, v) in enumerate(p_labels):
            self.m_labels[v] = i * norm_factor

    # Don't fit to anything
    def fit(self, p_training_set: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(**{self.m_column: lambda v: self.m_labels[v]})


"""
class MultiBinClassEncodingPreprocessor(DataPreprocessor):
    m_column: str
    m_encoder: sk_preproc.OneHotEncoding


    def __init__(self, p_column: str) -> None:
        self.m_column = p_column
        self.m_encoder = sk_preproc.OneHotEncoding(sparse_output = False)


    def fit(self, p_training_set: pd.DataFrame) -> None:
        self.m_encoder.fit(p_training_set[[self.m_column]])


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        new_columns = [ self.m_column + "_" + c for c in self.m_encoder.categories_[0]]
        new_values = pd.DataFrame(
            data = self.m_encoder.transform(p_df[[self.m_column]]),
            columns = new_columns
        )
        res = p_df.join(new_values)
        res = res.drop(columns = [self.m_column])
        return res
"""


class DropColumnsPreprocessor(DataPreprocessor):
    m_columns: list[str]


    def __init__(self, *p_columns):
        self.m_columns = p_columns


    # Don't fit on training set
    def fit(self, p_training_set: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        return p_df.drop(columns = [self.m_column])


class DropConditionalPreprocessor(DataPreprocessor):
    m_conditional: callable


    def __init__(self, p_conditional: callable):
        self.m_conditional = p_conditional


    # Don't fit on training set
    def fit(self, p_training_set: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        return p_df.drop(index = p_df.index[p_df.apply(self.m_conditional, axis = 1)])


class LowercasePreprocessor(DataPreprocessor):
    m_column: str


    def __init__(self, p_column: str):
        self.m_column = p_column


    def fit(self, p_df: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        p_df[self.m_column] = p_df[self.m_column].map(lambda x: x.lower())
        return p_df


class RemoveRegexPreprocessor:
    m_regex: re.Pattern
    m_column: str


    def __init__(self, p_regex: re.Pattern, m_column: str = "text"):
        self.m_regex = p_regex
        self.m_column = m_column


    def fit(self, p_training_set: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        replaced = p_df.copy()
        replaced[self.m_column] = [re.sub(self.m_regex, "", row[self.m_column]) for (index, row) in p_df.iterrows()] # list(p_df[self.m_column].map(lambda s: re.sub(self.m_regex, "", s)))
        return replaced

remove_hashtags_preprocessor = RemoveRegexPreprocessor(re.compile(r"#[a-zA-Z0-9]+"))
remove_pings_preprocessor = RemoveRegexPreprocessor(re.compile(r"@[a-zA-Z0-9]+"))


class TextToCountVectorPreprocessor(DataPreprocessor):
    m_column: str
    m_word_list: list[str]
    m_consume_column: bool
    m_unique_key: str

    def __init__(self, p_column: str, p_word_list: list[str], unique_key: str = "tweet_id", consume_column: bool = True):
        self.m_column = p_column
        self.m_word_list = p_word_list
        self.m_consume_column = consume_column
        self.m_unique_key = unique_key


    # Don't fit anything
    def fit(self, p_training_set: pd.DataFrame) -> None: pass


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        word_detection_columns = pd.DataFrame(
            [[row[self.m_unique_key]] + [int(word in row[self.m_column]) for word in self.m_word_list] for (index, row) in p_df.iterrows()],
            columns = [self.m_unique_key] + ["contains_word_" + word for word in self.m_word_list]
        )
        new_df = pd.merge(p_df, word_detection_columns, on=self.m_unique_key)

        if self.m_consume_column:
            new_df = new_df.drop(columns=[self.m_column])
        
        return new_df


class TFIDFPreprocessor(DataPreprocessor):
    m_column: str
    m_unique_key: str
    m_consume_column: bool

    m_idf_scores: dict[str: float]


    def __init__(self, p_column: str, p_unique_key: str = "tweet_id", p_consume_column: bool = True):
        self.m_column = p_column
        self.m_unique_key = p_unique_key
        self.m_consume_column = p_consume_column


    def fit(self, p_training_set: pd.DataFrame) -> None:
        document_count = len(p_training_set[self.m_column])

        # Get the number of document each word appears in
        word_counts = {}
        for (index, row) in p_training_set.iterrows():
            for word in set(split_words(row[self.m_column])):
                if word in word_counts:
                    word_counts[word] += 1
                else:
                    word_counts[word] = 1

        # Calculate document frequency scores
        self.m_idf_scores = {
            word: np.log(float(document_count) / float(word_counts[word]))
            for word in iter(word_counts)
        }


    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        def _calculate_document_score(p_document: str):
            word_list = split_words(p_document)
            unique_words, counts = np.unique(word_list, return_counts = True)
            word_count = np.sum(counts)
            inv_word_count = 1.0 / word_count
            if word_count == 0:
                print("Errored document:")
                print(p_document)
                print(unique_words)
                print(word_list)

            term_frequency = {}
            for (word, count) in zip(unique_words, counts):
                term_frequency[word] = count * inv_word_count

            return [
                term_frequency.get(word, 0.0) * self.m_idf_scores[word]
                for word in iter(self.m_idf_scores)
            ]
        
        tf_idf = pd.DataFrame(
            [
                _calculate_document_score(row[self.m_column]) + [row[self.m_unique_key]]
                for (index, row) in p_df.iterrows()
            ],
            columns = ["word_" + word for word in iter(self.m_idf_scores)] + [self.m_unique_key]
        )

        result = pd.merge(p_df, tf_idf, on = self.m_unique_key)

        if self.m_consume_column:
            result = result.drop(columns = self.m_column)

        return result


class DeleteLinksPreprocessor(DataPreprocessor):

    m_column: str
    m_regex: re.Pattern

    def __init__(self, p_column: str = "text"):
        self.m_column = p_column
        self.m_regex = re.compile(r'https?://\S+|www\.\S+')

    def fit(self, p_training_set: pd.DataFrame) -> None:
        pass

    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:

        res = p_df.copy()

        res[self.m_column] = res[self.m_column].map(
            lambda text:
                re.sub(self.m_regex, '', text)
                if isinstance(text, str)
                else text
        )

        return res
    

class DeleteStopWordsPreprocessor(DataPreprocessor):

    m_column: str
    m_stop_words: set

    def __init__(self, p_column: str = "text", p_language: str = "english"):

        self.m_column = p_column
        self.m_stop_words = set(stopwords.words(p_language))

    def fit(self, p_training_set: pd.DataFrame) -> None:
        pass

    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:

        res = p_df.copy()

        res[self.m_column] = res[self.m_column].map(
            lambda text:
                ' '.join([
                    word for word in text.split()
                    if word.lower() not in self.m_stop_words
                ])
                if isinstance(text, str)
                else text
        )

        return res
    
class LemmatizationPreprocessor(DataPreprocessor):

    m_column: str

    def __init__(self, p_column: str = "text"):
        self.m_column = p_column

    def fit(self, p_training_set: pd.DataFrame) -> None:
        pass

    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:

        def lemmatize(text):

            if not isinstance(text, str):
                return ''

            doc = lem(text)

            return ' '.join([
                token.lemma_
                for token in doc
            ])

        res = p_df.copy()

        res[self.m_column] = res[self.m_column].map(lemmatize)

        return res


class NGramsPreprocessor(DataPreprocessor):
    m_column: str
    m_n_grams: int

    def __init__(self, p_column: str = "text", p_n_grams: int = 2):
        self.m_column = p_column
        self.m_n_grams = p_n_grams

    def fit(self, p_training_set: pd.DataFrame) -> None:
        pass

    def transform(self, p_df: pd.DataFrame) -> pd.DataFrame:
        def generate_n_grams(text):
            if not isinstance(text, str):
                return []

            words = text.split()

            if len(words) < self.m_n_grams:
                return []

            return [
                ' '.join(gram)
                for gram in ngrams(words, self.m_n_grams)
            ]

        res = p_df.copy()
        new_column_name = f"{self.m_n_grams}_grams"
        res[new_column_name] = res[self.m_column].map(generate_n_grams)
        return res