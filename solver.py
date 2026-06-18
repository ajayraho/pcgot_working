from z3 import *
import re
from collections import defaultdict
from fol_parser import parse_fol

# =========================
# CONFIG
# =========================
DEBUG_SOLVER = True

SOLVER_TIMEOUT_MS = 10000

def detect_predicate_inconsistencies(premises, query):

    all_fol = premises + [query]

    predicate_arities = defaultdict(set)

    pattern = r'([A-Za-z_][A-Za-z0-9_]*)\((.*?)\)'

    for fol in all_fol:

        matches = re.findall(pattern, fol)

        for pred, args in matches:

            args = args.strip()

            if not args:
                arity = 0
            else:
                arity = len(
                    [x for x in args.split(",")]
                )

            predicate_arities[pred].add(arity)

    inconsistencies = []

    for pred, arities in predicate_arities.items():

        if len(arities) > 1:

            inconsistencies.append(
                (pred, sorted(arities))
            )

    return inconsistencies



# =========================
# SOLVER CLASS
# =========================

class FOLSolver:

    def __init__(self):

        self.solver = Solver()
        self.solver.set(timeout=SOLVER_TIMEOUT_MS)

    # =========================
    # ADD PREMISES
    # =========================
    def add_premises(self, premises):
        for fol in premises:
            if "UNPARSEABLE" in fol:
                print("\n⚠️ Skipping malformed premise:")
                print(fol)
                continue
            try:
                parsed = parse_fol(fol)
                self.solver.add(parsed)
                if DEBUG_SOLVER:
                    print("\n✅ PREMISE ADDED")
                    print(parsed)
            except Exception as e:
                print(f"\n❌ Failed premise parse:")
                print(fol)
                print(str(e))

    # =========================
    # ADD LEMMAS
    # =========================

    def add_lemmas(self, lemmas):

        for fol in lemmas:

            try:

                parsed = parse_fol(fol)

                self.solver.add(parsed)
                if DEBUG_SOLVER:
                    print("\n✅ LEMMA ADDED")
                    print(parsed)

            except Exception as e:

                print(f"\n❌ Failed lemma parse:")
                print(fol)
                print(str(e))

    # =========================
    # CHECK ENTAILMENT
    # =========================
    
    def check_entailment(self, query_fol):
    
        print("\n" + "=" * 60)
        print("CHECKING ENTAILMENT")
        print("=" * 60)
    
        try:
    
            query_expr = parse_fol(query_fol)
            issues = detect_predicate_inconsistencies(
                [
                    str(x)
                    for x in self.solver.assertions()
                ],
                query_fol
            )

            if issues:

                print("\n" + "!" * 60)
                print("PREDICATE ARITY MISMATCH DETECTED")

                for pred, arities in issues:

                    print(
                        f"{pred}: arities={arities}"
                    )

                print("!" * 60)
    
        except Exception as e:
    
            return {
                "status": "QUERY_PARSE_ERROR",
                "error": str(e),
            }
    
        print("\nQUERY:")
        print(query_expr)
    
        self.solver.push()
    
        negated_query = Not(query_expr)
    
        print("\nNEGATED QUERY:")
        print(negated_query)
    
        self.solver.add(negated_query)
    
        print("\nCURRENT SOLVER ASSERTIONS:")
    
        for a in self.solver.assertions():
            print(a)
    
        result = self.solver.check()
    
        print("\nZ3 RESULT:")
        print(result)
    
        if result == sat:
    
            print("\nMODEL:")
            print(self.solver.model())
    
        self.solver.pop()
    
        if result == unsat:
    
            return {
                "status": "ENTAILED",
                "z3_result": str(result),
            }
    
        elif result == sat:
    
            return {
                "status": "NOT_ENTAILED",
                "z3_result": str(result),
            }
    
        return {
            "status": "UNKNOWN",
            "z3_result": str(result),
        }


    # =========================
    # CHECK 3-WAY ENTAILMENT
    # =========================
    
    def check_three_way_entailment(self, query_fol):
    
        print("CHECKING 3-WAY ENTAILMENT")
        try:
    
            query_expr = parse_fol(query_fol)
    
        except Exception as e:
    
            return {
                "status": "QUERY_PARSE_ERROR",
                "error": str(e),
            }
    
        print("\nQUERY:")
        print(query_expr)
    
        # ============================================================
        # TEST 1:
        # premises ⊨ query
        #
        # Check:
        # premises ∧ ¬query
        # ============================================================
    
        self.solver.push()
    
        negated_query = Not(query_expr)
    
        print("\n[TEST 1] premises ∧ ¬query")
    
        self.solver.add(negated_query)
    
        result_query = self.solver.check()
    
        print("Z3:", result_query)
    
        self.solver.pop()
    
        # ============================================================
        # TEST 2:
        # premises ⊨ ¬query
        #
        # Check:
        # premises ∧ query
        # ============================================================
    
        self.solver.push()
    
        print("\n[TEST 2] premises ∧ query")
    
        self.solver.add(query_expr)
    
        result_negation = self.solver.check()
    
        print("Z3:", result_negation)
    
        self.solver.pop()
    
        # ============================================================
        # FINAL DECISION
        # ============================================================
    
        if result_query == unsat:
            final_label = "True"
            z3_result = "entails"
        elif result_negation == unsat:
            final_label = "False"
            z3_result = "contradiction"
        else:
            final_label = "Unknown"
            z3_result = "unknown"
        return {
            "status": final_label,
            "z3_result": z3_result,
            "query_test": str(result_query),
            "negation_test": str(result_negation),
        }


# ============================================================
# SIMPLE WRAPPER
# ============================================================

def solve_entailment(premises, query):

    solver = FOLSolver()

    solver.add_premises(premises)

    return solver.check_entailment(query)

def solve_three_way_entailment(premises, query):

    solver = FOLSolver()

    solver.add_premises(premises)

    return solver.check_three_way_entailment(query)