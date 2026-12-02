
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ============================================================
# BUREAU + BUREAU_BALANCE
# ============================================================

def aggregate_bureau_features(
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
) -> pd.DataFrame:

    bureau_balance_agg = (
        bureau_balance
        .groupby("SK_ID_BUREAU")
        .agg(
            BUREAU_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
            BUREAU_STATUS_UNIQUE=("STATUS", "nunique"),
        )
        .reset_index()
    )

    bureau_with_balance = bureau.merge(
        bureau_balance_agg,
        on="SK_ID_BUREAU",
        how="left",
    )

    bureau_agg = (
        bureau_with_balance
        .groupby("SK_ID_CURR")
        .agg(
            BUREAU_COUNT=("SK_ID_BUREAU", "count"),
            BUREAU_ACTIVE_COUNT=(
                "CREDIT_ACTIVE",
                lambda x: (x == "Active").sum(),
            ),
            BUREAU_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
            BUREAU_CREDIT_SUM_MAX=("AMT_CREDIT_SUM", "max"),
            BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
            BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
            BUREAU_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
            BUREAU_PROLONG_SUM=("CNT_CREDIT_PROLONG", "sum"),
            BUREAU_MONTHS_MEAN=("BUREAU_MONTHS_COUNT", "mean"),
        )
        .reset_index()
    )

    return bureau_agg


# ============================================================
# PREVIOUS_APPLICATION
# ============================================================

def aggregate_previous_features(
    previous_application: pd.DataFrame,
) -> pd.DataFrame:

    previous = previous_application.copy()

    previous_agg = (
        previous
        .groupby("SK_ID_CURR")
        .agg(
            PREV_COUNT=("SK_ID_PREV", "count"),

            PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
            PREV_AMT_APPLICATION_MAX=("AMT_APPLICATION", "max"),

            PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
            PREV_AMT_CREDIT_MAX=("AMT_CREDIT", "max"),

            PREV_AMT_DOWN_PAYMENT_MEAN=("AMT_DOWN_PAYMENT", "mean"),

            PREV_DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),

            PREV_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
        )
        .reset_index()
    )

    previous["PREV_CREDIT_APPLICATION_RATIO"] = (
        previous["AMT_CREDIT"]
        / previous["AMT_APPLICATION"].replace(0, np.nan)
    )

    amount_features = (
        previous
        .groupby("SK_ID_CURR")
        .agg(
            PREV_AMT_APPLICATION_MIN=("AMT_APPLICATION", "min"),
            PREV_AMT_APPLICATION_STD=("AMT_APPLICATION", "std"),
            PREV_AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
            PREV_AMT_GOODS_PRICE_MEAN=("AMT_GOODS_PRICE", "mean"),
            PREV_RATE_DOWN_PAYMENT_MEAN=("RATE_DOWN_PAYMENT", "mean"),
            PREV_CREDIT_APPLICATION_RATIO_MEAN=(
                "PREV_CREDIT_APPLICATION_RATIO", "mean"
            ),
        )
        .reset_index()
    )

    previous_agg = previous_agg.merge(
        amount_features,
        on="SK_ID_CURR",
        how="left",
    )

    status_features = (
        previous
        .groupby("SK_ID_CURR")
        .agg(
            PREV_APPROVED_COUNT=(
                "NAME_CONTRACT_STATUS",
                lambda x: (x == "Approved").sum(),
            ),
            PREV_REFUSED_COUNT=(
                "NAME_CONTRACT_STATUS",
                lambda x: (x == "Refused").sum(),
            ),
            PREV_CANCELED_COUNT=(
                "NAME_CONTRACT_STATUS",
                lambda x: (x == "Canceled").sum(),
            ),
        )
        .reset_index()
    )

    previous_agg = previous_agg.merge(
        status_features,
        on="SK_ID_CURR",
        how="left",
    )

    previous_agg["PREV_APPROVAL_RATE"] = (
        previous_agg["PREV_APPROVED_COUNT"]
        / previous_agg["PREV_COUNT"]
    )

    previous_agg["PREV_REFUSAL_RATE"] = (
        previous_agg["PREV_REFUSED_COUNT"]
        / previous_agg["PREV_COUNT"]
    )

    time_features = (
        previous
        .groupby("SK_ID_CURR")
        .agg(
            PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
            PREV_DAYS_DECISION_MIN=("DAYS_DECISION", "min"),
            PREV_DAYS_DECISION_STD=("DAYS_DECISION", "std"),
        )
        .reset_index()
    )

    previous_agg = previous_agg.merge(
        time_features,
        on="SK_ID_CURR",
        how="left",
    )

    contract_features = (
        pd.crosstab(
            previous["SK_ID_CURR"],
            previous["NAME_CONTRACT_TYPE"],
        )
        .add_prefix("PREV_CONTRACT_")
        .reset_index()
    )

    previous_agg = previous_agg.merge(
        contract_features,
        on="SK_ID_CURR",
        how="left",
    )

    return previous_agg


# ============================================================
# INSTALLMENTS_PAYMENTS
# ============================================================

def aggregate_installments_features(
    installments_payments: pd.DataFrame,
) -> pd.DataFrame:

    installments = installments_payments.copy()

    installments["PAYMENT_DELAY"] = (
        installments["DAYS_ENTRY_PAYMENT"]
        - installments["DAYS_INSTALMENT"]
    ).clip(lower=0)

    installments["PAYMENT_SHORTFALL"] = (
        installments["AMT_INSTALMENT"]
        - installments["AMT_PAYMENT"]
    ).clip(lower=0)

    installments["PAYMENT_RATIO"] = (
        installments["AMT_PAYMENT"]
        / installments["AMT_INSTALMENT"].replace(0, np.nan)
    )

    installments_agg = (
        installments
        .groupby("SK_ID_CURR")
        .agg(
            INSTALLMENTS_COUNT=("SK_ID_PREV", "count"),

            PAYMENT_DELAY_MEAN=("PAYMENT_DELAY", "mean"),
            PAYMENT_DELAY_MAX=("PAYMENT_DELAY", "max"),

            PAYMENT_SHORTFALL_MEAN=("PAYMENT_SHORTFALL", "mean"),
            PAYMENT_SHORTFALL_MAX=("PAYMENT_SHORTFALL", "max"),

            PAYMENT_RATIO_MEAN=("PAYMENT_RATIO", "mean"),

            PAYMENT_AMOUNT_MEAN=("AMT_PAYMENT", "mean"),
            INSTALLMENT_AMOUNT_MEAN=("AMT_INSTALMENT", "mean"),
        )
        .reset_index()
    )

    return installments_agg


# ============================================================
# CREDIT_CARD_BALANCE
# ============================================================

def aggregate_credit_card_features(
    credit_card_balance: pd.DataFrame,
) -> pd.DataFrame:

    credit_card = credit_card_balance.copy()

    credit_card_agg = (
        credit_card
        .groupby("SK_ID_CURR")
        .agg(
            CC_COUNT=("SK_ID_PREV", "nunique"),

            CC_AMT_BALANCE_MEAN=("AMT_BALANCE", "mean"),
            CC_AMT_BALANCE_MAX=("AMT_BALANCE", "max"),

            CC_AMT_CREDIT_LIMIT_MEAN=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
            CC_AMT_CREDIT_LIMIT_MAX=("AMT_CREDIT_LIMIT_ACTUAL", "max"),

            CC_AMT_DRAWINGS_MEAN=("AMT_DRAWINGS_CURRENT", "mean"),
            CC_AMT_DRAWINGS_MAX=("AMT_DRAWINGS_CURRENT", "max"),

            CC_AMT_PAYMENT_MEAN=("AMT_PAYMENT_CURRENT", "mean"),

            CC_CNT_DRAWINGS_MEAN=("CNT_DRAWINGS_CURRENT", "mean"),

            CC_SK_DPD_MEAN=("SK_DPD", "mean"),
            CC_SK_DPD_MAX=("SK_DPD", "max"),

            CC_MONTHS_BALANCE=("MONTHS_BALANCE", "count"),
        )
        .reset_index()
    )

    credit_card["CC_UTILIZATION"] = (
        credit_card["AMT_BALANCE"]
        / credit_card["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    )

    cc_utilization = (
        credit_card
        .groupby("SK_ID_CURR")
        .agg(
            CC_UTILIZATION_MEAN=("CC_UTILIZATION", "mean"),
            CC_UTILIZATION_MAX=("CC_UTILIZATION", "max"),
        )
        .reset_index()
    )

    credit_card_agg = credit_card_agg.merge(
        cc_utilization,
        on="SK_ID_CURR",
        how="left",
    )

    return credit_card_agg


# ============================================================
# POS_CASH_BALANCE
# ============================================================

def aggregate_pos_features(
    pos_cash_balance: pd.DataFrame,
) -> pd.DataFrame:

    pos = pos_cash_balance.copy()

    pos_agg = (
        pos
        .groupby("SK_ID_CURR")
        .agg(
            POS_COUNT=("SK_ID_PREV", "nunique"),

            POS_MONTHS_COUNT=("MONTHS_BALANCE", "count"),

            POS_CNT_INSTALMENT_MEAN=("CNT_INSTALMENT", "mean"),
            POS_CNT_INSTALMENT_FUTURE_MEAN=(
                "CNT_INSTALMENT_FUTURE", "mean"
            ),

            POS_SK_DPD_MEAN=("SK_DPD", "mean"),
            POS_SK_DPD_MAX=("SK_DPD", "max"),

            POS_SK_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
            POS_SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),

            POS_NAME_CONTRACT_STATUS_COUNT=(
                "NAME_CONTRACT_STATUS", "count"
            ),
        )
        .reset_index()
    )

    pos["POS_DPD_FLAG"] = (
        pos["SK_DPD"] > 0
    ).astype(int)

    pos_dpd_rate = (
        pos
        .groupby("SK_ID_CURR")
        .agg(
            POS_DPD_RATE=("POS_DPD_FLAG", "mean")
        )
        .reset_index()
    )

    pos_agg = pos_agg.merge(
        pos_dpd_rate,
        on="SK_ID_CURR",
        how="left",
    )

    return pos_agg


# ============================================================
# MERGE ALL FEATURES INTO APPLICATION DATA
# ============================================================

def add_all_tables(
    application: pd.DataFrame,
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
    previous_application: pd.DataFrame,
    installments_payments: pd.DataFrame,
    credit_card_balance: pd.DataFrame,
    pos_cash_balance: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("Starting get done table")
    
    result = application.copy()
    
    bins = [-1, 0, 2, 5, float("inf")]
    labels = ["0", "1–2", "3–5", "6+"]
    
    result["CHILDREN_GROUP"] = pd.cut(result["CNT_CHILDREN"],bins=bins,labels=labels).astype(str)
    
    result["GOOGS_PRICE_GROUP"] = pd.qcut(result["AMT_GOODS_PRICE"], q=10).astype(str)
    
    result["AGE"] = -result["DAYS_BIRTH"] / 365.25

    result["AGE_GROUP"] = pd.qcut(result["AGE"], q=10).astype(str)
    
    feature_tables = [
        aggregate_bureau_features(bureau, bureau_balance),
        aggregate_previous_features(previous_application),
        aggregate_installments_features(installments_payments),
        aggregate_credit_card_features(credit_card_balance),
        aggregate_pos_features(pos_cash_balance),
    ]

    for features in feature_tables:
        result = result.merge(
            features,
            on="SK_ID_CURR",
            how="left",
            validate="one_to_one",
        )

    logger.info("End get done table")
    
    return result
