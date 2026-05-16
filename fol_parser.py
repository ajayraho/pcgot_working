import re

from pyparsing import (
    Word,
    alphas,
    alphanums,
    Forward,
    Suppress,
    Group,
    delimitedList,
    oneOf,
    infixNotation,
    opAssoc,
    ParserElement,
    Literal,
    ParseException,
    OneOrMore,
    pyparsing_common,
    Optional,
)
from pyparsing.results import ParseResults

from z3 import *

# =========================
# CONFIG
# =========================

LOGIC_DOMAIN_SORT = DeclareSort("Entity")
DEBUG_PARSER = True

# supported operators
NOT_OP = "¬"
AND_OP = "∧"
OR_OP = "∨"
IMPLIES_OP = "→"
IFF_OP = "↔"
XOR_OP = "⊕"

FORALL_OP = "∀"
EXISTS_OP = "∃"

# =========================
# GLOBAL SYMBOL TABLES
# =========================

PREDICATES = {}
CONSTANTS = {}
VARIABLES = {}

# =========================
# PARSER SETUP
# =========================

ParserElement.enablePackrat()

identifier = Word(alphas, alphanums + "_-")

number = pyparsing_common.number

term = Forward()
expr = Forward()

LPAR, RPAR, COMMA = map(Suppress, "(),")

function_term = (
    identifier("fname")
    + LPAR
    + Group(Optional(delimitedList(term)))("fargs")
    + RPAR
)


# =========================
# SYMBOL HELPERS
# =========================

def get_constant(name):

    if name not in CONSTANTS:
        CONSTANTS[name] = Const(name, LOGIC_DOMAIN_SORT)

    return CONSTANTS[name]


def get_variable(name):

    if name not in VARIABLES:
        VARIABLES[name] = Const(name, LOGIC_DOMAIN_SORT)

    return VARIABLES[name]


def get_predicate(name, arity):

    key = (name, arity)

    if key not in PREDICATES:
        PREDICATES[key] = Function(
            name,
            *([LOGIC_DOMAIN_SORT] * arity),
            BoolSort()
        )

    return PREDICATES[key]

FUNCTIONS = {}

def get_function(name, arity):

    key = (name, arity)

    if key not in FUNCTIONS:

        FUNCTIONS[key] = Function(
            name,
            *([LOGIC_DOMAIN_SORT] * arity),
            LOGIC_DOMAIN_SORT
        )

    return FUNCTIONS[key]


# =========================
# ATOM PARSING
# =========================
def parse_atom(tokens):

    name = tokens[0]

    args = tokens[1:]

    z3_args = []

    for arg in args:

        arg = unwrap(arg)

        if isinstance(arg, (str, int)):
            arg = str(arg)
            if arg in VARIABLES:
                z3_args.append(
                    get_variable(arg)
                )

            else:
                z3_args.append(
                    get_constant(arg)
                )

        else:
            z3_args.append(arg)

    pred = get_predicate(
        name,
        len(z3_args)
    )

    return pred(*z3_args)


arg_list = delimitedList(term)

term <<= (
    function_term
    | identifier
    | number
)

predicate = (
    (identifier("name")
    + LPAR
    + Group(arg_list)("args")
    + RPAR)
    | identifier("zero_name")
)

def parse_function(tokens):

    name = tokens["fname"]

    args = []

    for arg in tokens["fargs"]:

        arg = unwrap(arg)

        if isinstance(arg, (str, int, float)):

            arg = str(arg)

            if arg in VARIABLES:
                arg = get_variable(arg)
            else:
                arg = get_constant(arg)

        args.append(arg)

    fn = get_function(
        name,
        len(args)
    )

    return fn(*args)

function_term.setParseAction(parse_function)

def parse_predicate(tokens):

    if "zero_name" in tokens:

        pred = get_predicate(
            tokens["zero_name"],
            0
        )

        return pred()

    return parse_atom(
        [tokens["name"]] + list(tokens["args"])
    )

predicate.setParseAction(parse_predicate)

# =========================
# QUANTIFIER PARSING
# =========================

# quantifier_expr = (
#     oneOf(f"{FORALL_OP} {EXISTS_OP}")("quant")
#     + Group(OneOrMore(identifier))("vars")
#     + (
#         Group(LPAR + expr + RPAR)
#         | expr
#     )("body")
# )
quantifier_expr = (
    oneOf(f"{FORALL_OP} {EXISTS_OP}")("quant")
    + identifier("var")
    + expr("body")
)

def extract_quantifier_chain(tokens):

    quantifiers = []

    current = tokens

    while True:

        quantifiers.append((
            current["quant"],
            current["vars"]
        ))

        body = current["body"]

        if (
            isinstance(body, ParseResults)
            and "quant" in body
        ):
            current = body

        else:
            return quantifiers, unwrap(body)

def parse_quantifier(tokens):
    quantifier = tokens["quant"]
    var_name = tokens["var"]
    body = unwrap(tokens["body"])

    var = get_variable(var_name)

    if quantifier == FORALL_OP:
        return ForAll([var], body)
    else:
        return Exists([var], body)

quantifier_expr.setParseAction(parse_quantifier)

# =========================
# BASE EXPRESSIONS
# =========================

equals_expr = (
    term("lhs")
    + (
        Literal("=")
        | Literal("≠")
        | Literal("!=")
        | Literal(">")
        | Literal("<")
        | Literal(">=")
        | Literal("<=")
    )("op")
    + term("rhs")
)

base_expr = (
    quantifier_expr
    | equals_expr
    | predicate
    | Group(LPAR + expr + RPAR).setParseAction(
        lambda t: unwrap(t[0])
    )
)

# =========================
# LOGICAL OPERATORS
# =========================

def make_not(tokens):

    return Not(
        unwrap(tokens[0][1])
    )


def make_and(tokens):

    args = [
        unwrap(t)
        for t in tokens[0][0::2]
    ]

    return And(*args)


def make_or(tokens):

    args = [
        unwrap(t)
        for t in tokens[0][0::2]
    ]

    return Or(*args)


def make_xor(tokens):

    lhs = unwrap(tokens[0][0])
    rhs = unwrap(tokens[0][2])

    return Xor(lhs, rhs)


def make_implies(tokens):

    lhs = unwrap(tokens[0][0])
    rhs = unwrap(tokens[0][2])

    return Implies(lhs, rhs)


def make_iff(tokens):

    lhs = unwrap(tokens[0][0])
    rhs = unwrap(tokens[0][2])

    return BoolVal(True) if lhs.eq(rhs) else lhs == rhs


expr <<= infixNotation(
    base_expr,
    [
        (
            Literal(NOT_OP),
            1,
            opAssoc.RIGHT,
            make_not
        ),

        (
            Literal(AND_OP),
            2,
            opAssoc.LEFT,
            make_and
        ),

        (
            Literal(OR_OP),
            2,
            opAssoc.LEFT,
            make_or
        ),

        (
            Literal(XOR_OP),
            2,
            opAssoc.LEFT,
            make_xor
        ),

        (
            Literal(IMPLIES_OP),
            2,
            opAssoc.RIGHT,
            make_implies
        ),

        (
            Literal(IFF_OP),
            2,
            opAssoc.LEFT,
            make_iff
        ),
    ]
)


def parse_equals(tokens):

    lhs = unwrap(tokens["lhs"])
    rhs = unwrap(tokens["rhs"])

    if isinstance(lhs, str):
        lhs = get_constant(lhs)

    if isinstance(rhs, str):
        rhs = get_constant(rhs)

    op = tokens["op"]

    if op == "=":
        return lhs == rhs

    if op in ["≠", "!="]:
        return lhs != rhs

    if op == ">":
        return get_predicate("GreaterThan", 2)(lhs, rhs)

    if op == "<":
        return get_predicate("LessThan", 2)(lhs, rhs)

    if op == ">=":
        return get_predicate("GreaterEqual", 2)(lhs, rhs)

    if op == "<=":
        return get_predicate("LessEqual", 2)(lhs, rhs)


equals_expr.setParseAction(parse_equals)

# ============================================================
# UNWRAP PARSER RESULTS
# ============================================================

def unwrap(x):

    while isinstance(x, ParseResults):

        if len(x) == 1:
            x = x[0]
        else:
            break

    return x

def normalize_predicate_arguments(fol_string):
    def repl(match):
        pred = match.group(1)
        args = match.group(2)
        normalized_args = []
        for arg in args.split(","):
            arg = arg.strip()
            if " " in arg and "(" not in arg:
                arg = "_".join(arg.split())
            normalized_args.append(arg)
        return f"{pred}({', '.join(normalized_args)})"
    return re.sub(
        r'([A-Za-z_][A-Za-z0-9_]*)\((.*?)\)',
        repl,
        fol_string
    )
    
# =========================
# PUBLIC API
# =========================

def parse_fol(fol_string):

    fol_string = fol_string.strip()
    fol_string = fol_string.replace("[", "(")
    fol_string = fol_string.replace("]", ")")
    fol_string = fol_string.replace("\u200b", "")

    # ============================================================
    # 0. CANONICALIZE EQUALITY (Fixing the SameAs disease)
    # ============================================================
    # Converts SameAs(A, B) or Equals(A, B) into A = B
    fol_string = re.sub(r'(?:SameAs|IsSameAs|Equals)\(([^,]+),\s*([^)]+)\)', r'\1 = \2', fol_string)
    
    # ============================================================
    # 1. SANITIZE LLM ASCII OPERATORS TO UNICODE
    # ============================================================
    fol_string = fol_string.replace("<->", "↔")
    fol_string = fol_string.replace("->", "→")
    fol_string = fol_string.replace(" v ", " ∨ ") # Spaces ensure we don't replace 'v' inside words
    fol_string = fol_string.replace(" V ", " ∨ ")
    fol_string = fol_string.replace("~", "¬")     # Proactive fix for NOT

    fol_string = fol_string.replace("&", "∧")
    fol_string = re.sub(r'\bor\b', '∨', fol_string)
    fol_string = re.sub(r'\band\b', '∧', fol_string)
    fol_string = re.sub(r'\bnot\b', '¬', fol_string)
    fol_string = re.sub(r'\bimplies\b', '→', fol_string)

    fol_string = re.sub(
        r'\b([0-9]+[A-Za-z_][A-Za-z0-9_]*)\b',
        r'NUM_\1',
        fol_string
    )

    # ============================================================
    # 2. CATCH CASE-INSENSITIVE BOOLEANS
    # ============================================================
    if fol_string.lower() in ["true", "⊤"]:
        return BoolVal(True)
    
    if fol_string.lower() in ["false", "⊥"]:
        return BoolVal(False)

    # ============================================================
    # NORMALIZE SPACED CONSTANTS
    # ============================================================

    fol_string = normalize_predicate_arguments(fol_string)

    # ============================================================
    # RECOVER MISSING PARENTHESES
    # ============================================================

    open_count = fol_string.count("(")
    close_count = fol_string.count(")")

    if open_count > close_count:

        missing = open_count - close_count

        if DEBUG_PARSER:
            print(f"\n⚠️ Recovering {missing} missing ')'")

        fol_string += ")" * missing

    if DEBUG_PARSER:
        print("\n" + "=" * 60)
        print("INPUT FOL:")
        print(fol_string)

    try:

        parsed = expr.parseString(
            fol_string,
            parseAll=True
        )[0]

        if DEBUG_PARSER:
            print("\nPARSED Z3:")
            print(parsed)
            print(type(parsed))

        return parsed

    except ParseException as pe:

        print("\n❌ PARSE EXCEPTION")
        print(pe)
        print(f"Line: {pe.line}")
        print(f"Column: {pe.column}")

        raise

    except Exception as e:

        print("\n❌ GENERAL PARSE FAILURE")
        print(str(e))

        raise