import os
import time
import pandas as pd

import config
import run

from run import (
    load_examples,
    INPUT_FILE,
    llm_wrapper,
    embed_fn,
    nli_score
)

from graph_state import GraphState
from orchestrator import Orchestrator
import sys
from contextlib import redirect_stdout
from contextlib import redirect_stderr

CONFIGURATIONS = {

    "CoT":{
        "beam":1,
        "got":False,
        "rl":False,
        "glossary":True,
        "no_verifier":False,
        "retrieval_only":False
    },

    "ToT":{
        "beam":3,
        "got":False,
        "rl":False,
        "glossary":True,
        "no_verifier":False,
        "retrieval_only":False
    },

    "ToT_GoT":{
        "beam":3,
        "got":True,
        "rl":False,
        "glossary":True,
        "no_verifier":False,
        "retrieval_only":False
    },

    "PC_GoT":{
        "beam":3,
        "got":True,
        "rl":True,
        "glossary":True,
        "no_verifier":False,
        "retrieval_only":False
    },

    "Ablation_No_Glossary":{
        "beam":3,
        "got":True,
        "rl":True,
        "glossary":False,
        "no_verifier":False,
        "retrieval_only":False
    },

    "Ablation_No_Verifier":{
        "beam":3,
        "got":True,
        "rl":True,
        "glossary":True,
        "no_verifier":True,
        "retrieval_only":False
    },

    "Ablation_No_Gen":{
        "beam":3,
        "got":True,
        "rl":True,
        "glossary":True,
        "no_verifier":False,
        "retrieval_only":True
    }
}


def make_dirs(cfg):

    root=f"test_results/{cfg}"

    os.makedirs(
        f"{root}/logs",
        exist_ok=True
    )

    os.makedirs(
        f"{root}/orchestrator_outputs",
        exist_ok=True
    )

    os.makedirs(
        f"{root}/translated",
        exist_ok=True
    )

    return root


def evaluate_pipeline(
    examples,
    cfg_name,
    settings
):

    root=make_dirs(
        cfg_name
    )

    os.environ[
        "PCGOT_ORCH_DIR"
    ]=f"{root}/orchestrator_outputs"

    os.environ[
        "PCGOT_TRANSLATED_DIR"
    ]=f"{root}/translated"

    os.environ[
        "PCGOT_LOG_DIR"
    ]=f"{root}/logs"


    old_beam=config.MAX_BEAM_SIZE
    old_got=config.ENABLE_ADAPTIVE_GOT
    old_rl=config.ENABLE_RL_POLICY

    config.MAX_BEAM_SIZE=settings["beam"]
    config.ENABLE_ADAPTIVE_GOT=settings["got"]
    config.ENABLE_RL_POLICY=settings["rl"]

    results=[]

    log_path=f"{root}/logs/run.log"

    with open(
        log_path,
        "w",
        encoding="utf-8",
        buffering=1
    ) as log_file:

        with redirect_stdout(
            log_file
        ), redirect_stderr(
            log_file
        ):

            for idx,ex in enumerate(
                examples
            ):

                print(
                    cfg_name,
                    idx+1
                )
                log_file.flush()

                start=time.time()

                try:

                    gs=GraphState(ex)

                    orch=Orchestrator(
                        gs,
                        llm_wrapper,
                        embed_fn,
                        nli_score
                    )

                    result=orch.solve()

                    runtime=time.time()-start

                    if settings[
                        "retrieval_only"
                    ]:

                        depth=1

                    else:

                        depth=max(

                            [

                                len(
                                    b.get(
                                        "history",
                                        []
                                    )
                                )

                                for b in getattr(
                                    orch,
                                    "branches",
                                    []
                                )

                            ],

                            default=0
                        )

                    prediction=(
                        "FOUND"
                        if len(
                            result.get(
                                "top_branches",
                                []
                            )
                        )>0
                        else
                        "UNKNOWN"
                    )

                    if settings[
                        "no_verifier"
                    ]:

                        prediction=(
                            "FOUND"
                            if prediction!="UNKNOWN"
                            else "UNKNOWN"
                        )

                    gold=ex[
                        "target"
                    ][
                        "label"
                    ]

                    correct=int(
                        str(
                            prediction
                        ).upper()
                        ==
                        str(
                            gold
                        ).upper()
                    )

                    results.append({

                        "example_id":
                        ex[
                            "example_id"
                        ],

                        "config":
                        cfg_name,

                        "correct":
                        correct,

                        "unknown":
                        int(
                            prediction==
                            "UNKNOWN"
                        ),

                        "runtime":
                        runtime,

                        "llm_calls":
                        getattr(
                            orch,
                            "llm_calls",
                            0
                        ),

                        "branches":
                        getattr(
                            orch,
                            "total_branches",
                            0
                        ),

                        "depth":
                        depth
                    })

                except Exception as e:
                    print(e)

    pd.DataFrame(
        results
    ).to_csv(
        f"{root}/raw.csv",
        index=False
    )

    config.MAX_BEAM_SIZE=old_beam
    config.ENABLE_ADAPTIVE_GOT=old_got
    config.ENABLE_RL_POLICY=old_rl

    return results


def summarize(df):

    rows=[]

    for cfg in df[
        "config"
    ].unique():

        sub=df[
            df[
                "config"
            ]==cfg
        ]

        rows.append({

            "config":cfg,

            "accuracy":
            sub[
                "correct"
            ].mean()*100,

            "unknown":
            sub[
                "unknown"
            ].mean()*100,

            "runtime":
            sub[
                "runtime"
            ].mean(),

            "llm_calls":
            sub[
                "llm_calls"
            ].mean(),

            "branches":
            sub[
                "branches"
            ].mean(),

            "depth":
            sub[
                "depth"
            ].mean()

        })

    return pd.DataFrame(
        rows
    )


def main():

    examples=load_examples(
        INPUT_FILE,
        0,
        5
    )

    all_results=[]

    for cfg,settings in CONFIGURATIONS.items():

        r=evaluate_pipeline(
            examples,
            cfg,
            settings
        )

        all_results.extend(
            r
        )

    summary=summarize(
        pd.DataFrame(
            all_results
        )
    )

    summary.to_csv(
        "test_results/benchmark_summary.csv",
        index=False
    )


if __name__=="__main__":
    main()