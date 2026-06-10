"""Indian intraday equity transaction charges.

Implemented exactly as given in the strategy spec.
"""


def equity_intraday_charges(quantity: float, buy_price: float, sell_price: float) -> float:
    turnover = (buy_price + sell_price) * quantity
    buy_turnover = buy_price * quantity
    sell_turnover = sell_price * quantity

    brokerage = 0.0005 * turnover

    stt = 0.00025 * sell_turnover
    sebi_turnover = 0.000001 * turnover

    transaction_charges = 0.0000297 * turnover

    gst = 0.18 * (brokerage + transaction_charges + sebi_turnover)
    stamp_duty = 0.00003 * buy_turnover

    total_charges = (
        brokerage + stt + sebi_turnover + transaction_charges + gst + stamp_duty + 0.01
    )
    return round(total_charges, 2)


if __name__ == "__main__":
    # spec sanity check
    print(equity_intraday_charges(100, 100, 100))
