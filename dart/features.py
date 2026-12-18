"""CPU code view: abstracted token n-grams and security-pattern features computed from Solidity source in memory."""
import re
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

KEEP = set("""
call value send transfer delegatecall callcode staticcall gas balance msg sender origin tx block timestamp now number
blockhash difficulty coinbase gaslimit keccak256 sha3 sha256 ripemd160 ecrecover selfdestruct suicide require assert revert
throw if else for while do return returns modifier onlyowner owner public external internal private payable view pure
constant function constructor mapping uint uint256 uint8 int address bool bytes bytes32 string emit event this length push
pragma solidity safemath add sub mul div mod unchecked approve allowance transferfrom random rand seed lottery bet
""".split())
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|[{}()\[\];.,=<>+\-*/%!&|^~?:]")


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def abstract_tokens(src):
    out = []
    for t in TOKEN.findall(strip_comments(src)):
        tl = t.lower()
        if t[0].isdigit():
            out.append("NUM")
        elif t[0].isalpha() or t[0] == "_":
            out.append(tl if tl in KEEP else "ID")
        else:
            out.append(t)
    return " ".join(out)


def _functions(src):
    """Rough function bodies: text from 'function' to the matching closing brace."""
    out = []
    for m in re.finditer(r"\bfunction\b[^{;]*\{", src):
        i, depth = m.end(), 1
        while i < len(src) and depth:
            depth += {"{": 1, "}": -1}.get(src[i], 0); i += 1
        out.append((m.group(0), src[m.end():i]))
    return out


PATTERNS = {
    "call_value": r"\.call\.value\s*\(|\.call\{\s*value",
    "low_call": r"\.call\s*[\({]",
    "send": r"\.send\s*\(",
    "transfer": r"\.transfer\s*\(",
    "delegatecall": r"\.delegatecall\s*\(",
    "callcode": r"\.callcode\s*\(",
    "timestamp": r"\bblock\.timestamp\b|\bnow\b",
    "blocknumber": r"\bblock\.number\b",
    "blockhash": r"\bblock\.blockhash\b|\bblockhash\s*\(",
    "difficulty": r"\bblock\.difficulty\b|\bblock\.coinbase\b",
    "tx_origin": r"\btx\.origin\b",
    "selfdestruct": r"\bselfdestruct\b|\bsuicide\b",
    "ecrecover": r"\becrecover\b",
    "safemath": r"\bSafeMath\b|\.add\(|\.sub\(|\.mul\(",
    "for_loop": r"\bfor\s*\(",
    "while_loop": r"\bwhile\s*\(",
    "array_length_loop": r"for\s*\([^;]*;[^;]*\.length",
    "require": r"\brequire\s*\(",
    "assert": r"\bassert\s*\(",
    "throw": r"\bthrow\b",
    "onlyowner": r"\bonlyOwner\b",
    "msg_sender_eq": r"msg\.sender\s*==|==\s*msg\.sender",
    "payable": r"\bpayable\b",
    "approve": r"\bfunction\s+approve\s*\(",
    "keccak": r"\bkeccak256\b|\bsha3\b",
    "arith_op": r"[^\+\-]\s[\+\-\*]\s|\+=|-=|\*=",
    "uint8": r"\buint8\b",
}


def pragma_version(src):
    m = re.search(r"pragma\s+solidity\s*[\^>=<~ ]*\s*0\.(\d+)\.(\d+)", src)
    return (int(m.group(1)), int(m.group(2))) if m else (4, 0)


def security_features(src):
    s = strip_comments(src)
    f = {k: len(re.findall(p, s)) for k, p in PATTERNS.items()}
    lines = max(s.count("\n"), 1)
    major, minor = pragma_version(s)
    f.update(lines=np.log1p(lines), pragma_minor=major + minor / 100, pre08=float(major < 8),
             n_functions=0, public_no_modifier=0, state_write_after_call=0, unchecked_call_stmt=0, call_in_loop=0,
             timestamp_in_condition=0, owner_assign_public=0)
    for head, body in _functions(s):
        f["n_functions"] += 1
        if re.search(r"\b(public|external)\b", head) and not re.search(r"\bonly\w+|\bview\b|\bpure\b|\bconstant\b", head):
            f["public_no_modifier"] += 1
            if re.search(r"\bowner\s*=", body):
                f["owner_assign_public"] += 1
        m = re.search(r"\.call\.value\s*\(|\.call\{\s*value|\.call\s*\(|\.send\s*\(", body)
        if m and re.search(r"\w+\s*\[[^\]]+\]\s*(=|-=|\+=)|\w+\s*(-=|\+=)", body[m.end():]):
            f["state_write_after_call"] += 1
        for st in re.findall(r"[^;{}]*\.(?:call|send|delegatecall)\s*[\({][^;]*;", body):
            if not re.search(r"\b(require|assert|if|return|bool)\b|=\s*\w*\.?\w*\.(call|send)", st):
                f["unchecked_call_stmt"] += 1
        for loop in re.finditer(r"\b(for|while)\s*\(", body):
            seg = body[loop.end(): loop.end() + 400]
            if re.search(r"\.(call|send|transfer)\s*[\({]", seg):
                f["call_in_loop"] += 1
        if re.search(r"\b(if|require)\s*\([^)]*(block\.timestamp|\bnow\b)", body):
            f["timestamp_in_condition"] += 1
    return f


class CodeView:
    """Fit on training contracts; transform any contracts. Sparse TF-IDF over abstracted 1-3-grams + dense pattern
    features (log-scaled), all CPU."""

    def __init__(self, max_features=20000):
        self.vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=max_features,
                                   sublinear_tf=True, lowercase=False)
        self.keys = None

    def fit(self, codes):
        self.vec.fit([abstract_tokens(c) for c in codes])
        return self

    def dense(self, codes):
        rows = [security_features(c) for c in codes]
        if self.keys is None:
            self.keys = sorted(rows[0])
        return np.log1p(np.array([[max(r[k], 0) for k in self.keys] for r in rows], dtype=float))

    def transform(self, codes):
        return self.vec.transform([abstract_tokens(c) for c in codes]), self.dense(codes)
