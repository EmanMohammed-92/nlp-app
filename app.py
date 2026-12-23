import re

import nltk
import spacy
import stanza
import streamlit as st
from spacy import displacy
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer

SUMMARIZERS = {
    "TextRank": TextRankSummarizer,
    "LexRank": LexRankSummarizer,
    "LSA": LsaSummarizer,
    "Luhn": LuhnSummarizer,
}


class ArabicTokenizer:
    """Simple tokenizer with the two methods sumy needs."""

    def to_sentences(self, text):
        return [s.strip() for s in re.split(r"(?<=[.!?؟])\s+|\n+", text) if s.strip()]

    def to_words(self, sentence):
        return re.findall(r"\w+", re.sub(r"[\u064B-\u065F]", "", sentence))


# cache_resource: load each model once, not on every click
@st.cache_resource(show_spinner="Loading spaCy model...")
def load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        spacy.cli.download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


@st.cache_resource(show_spinner="Loading Stanza model (first run downloads it)...")
def load_stanza(lang):
    # downloads only what is missing
    return stanza.Pipeline(lang)


@st.cache_resource
def load_nltk_data():
    for name in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(name, quiet=True)


def summarize(text, method, count, lang):
    load_nltk_data()
    tokenizer = ArabicTokenizer() if lang == "ar" else Tokenizer("english")
    parser = PlaintextParser.from_string(text, tokenizer)
    summarizer = SUMMARIZERS[method]()
    name = "arabic" if lang == "ar" else "english"
    summarizer.stop_words = frozenset(nltk.corpus.stopwords.words(name))
    return [str(s) for s in summarizer(parser.document, count)]


def spacy_page(text):
    doc = load_spacy()(text)
    st.subheader("Named entities")
    if doc.ents:
        st.html(displacy.render(doc, style="ent"))
    else:
        st.info("No entities found.")
    st.subheader("Tokens")
    st.dataframe(
        [{"token": t.text, "lemma": t.lemma_, "POS": t.pos_,
          "dependency": t.dep_, "stop word": t.is_stop} for t in doc],
        hide_index=True,
    )


def stanza_page(text, lang):
    doc = load_stanza(lang)(text)
    st.subheader("Tokens")
    st.dataframe(
        [{"sentence": i, "word": w.text, "lemma": w.lemma, "POS": w.upos,
          "dependency": w.deprel}
         for i, s in enumerate(doc.sentences, 1) for w in s.words],
        hide_index=True,
    )
    st.subheader("Named entities")
    if doc.ents:
        st.dataframe([{"entity": e.text, "type": e.type} for e in doc.ents], hide_index=True)
    else:
        st.info("No entities found.")


st.set_page_config(page_title="NLP Playground", layout="wide")
st.title("NLP Playground")

tool = st.sidebar.radio("Tool", ["spaCy", "Stanza", "Summarizers"])
lang = "en"
if tool != "spaCy":
    choice = st.sidebar.selectbox("Language", ["English", "Arabic"])
    lang = "ar" if choice == "Arabic" else "en"
if tool == "Summarizers":
    methods = st.sidebar.multiselect("Methods", list(SUMMARIZERS), default=list(SUMMARIZERS))
    count = st.sidebar.slider("Sentences in summary", 1, 10, 3)

text = st.text_area("Text", height=250, placeholder="Paste your text here")

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Enter some text first.")
    elif tool == "spaCy":
        spacy_page(text)
    elif tool == "Stanza":
        stanza_page(text, lang)
    elif not methods:
        st.warning("Choose at least one method.")
    else:
        for tab, method in zip(st.tabs(methods), methods):
            with tab:
                for sentence in summarize(text, method, count, lang):
                    st.markdown(f"- {sentence}")
