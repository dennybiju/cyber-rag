"""Tokenising shared by retrieval and answering."""
import re

STOP = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or
other our out over own same she should so some such than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours yourself""".split())
TOKEN = re.compile(r"[a-z0-9]+")


def stem(t):
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es"):
        return t[:-2]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokens(text):
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


def analyze(text):
    """Unigrams and bigrams, used by the TF-IDF step of the LSA embedder."""
    t = tokens(text)
    return t + [a + "_" + b for a, b in zip(t, t[1:])]
