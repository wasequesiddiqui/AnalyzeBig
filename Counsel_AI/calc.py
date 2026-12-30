"""Simple interest per instalment. No rate is hard-coded."""
from datetime import date

def interest(payments, rate, end, start_floor=None, excluded=None):
    """payments: [(date, amount)]; rate: % a year; start_floor: promised possession date for delay claims;
    excluded: (from, to) period to leave out, e.g. a moratorium allowed by an order."""
    rows = []
    for paid_on, amount in payments:
        start = max(paid_on, start_floor) if start_floor else paid_on
        days = max((end - start).days, 0)
        if excluded:
            a, b = excluded
            days -= max((min(end, b) - max(start, a)).days, 0)
        rows.append({"Paid on": paid_on, "Amount": amount, "From": start, "Days": days,
                     "Interest": round(amount * rate / 100 * days / 365, 2)})
    return rows

if __name__ == "__main__":
    r = interest([(date(2023, 1, 1), 100000)], 10, date(2024, 1, 1))
    assert r[0]["Interest"] == 10000.0
    print("ok")
