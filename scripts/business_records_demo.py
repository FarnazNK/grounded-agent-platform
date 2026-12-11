"""Read CRM and ERP records and optionally retrieve a policy from the RAG API."""

import argparse
import json
import os
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

FIXTURE = Path(__file__).resolve().parents[1] / "data/business_demo/records.json"


class NoRedirect(HTTPRedirectHandler):
    """Keep credentials on the configured service origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def configured(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} before using this service.")
    return value


def request_json(url_variable, path, authorization, payload=None):
    base_url = configured(url_variable).rstrip("/")
    parsed = urlsplit(base_url)
    if (
        parsed.username is not None
        or parsed.query
        or parsed.fragment
        or not parsed.hostname
        or not (
            parsed.scheme == "https"
            or (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise ValueError(f"{url_variable} must use HTTPS or loopback HTTP without credentials.")

    headers = {"Authorization": authorization, "Accept": "application/json"}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode()
    try:
        with build_opener(NoRedirect()).open(
            Request(base_url + path, data=body, headers=headers), timeout=15
        ) as response:
            return json.load(response, parse_float=Decimal)
    except URLError as exc:
        status = getattr(exc, "code", None)
        reason = f"HTTP {status}" if status else "connection failed"
        raise ValueError(f"{url_variable} request failed ({reason}).") from None


def erp_document(doctype, name):
    token = f"token {configured('ERPNEXT_API_KEY')}:{configured('ERPNEXT_API_SECRET')}"
    path = f"/api/resource/{quote(doctype, safe='')}/{quote(name, safe='')}"
    return request_json("ERPNEXT_URL", path, token)["data"]


def salesforce_case(case_number):
    if not re.fullmatch(r"[0-9]{1,32}", case_number):
        raise ValueError("The Salesforce case number must contain only digits.")
    version = configured("SALESFORCE_API_VERSION")
    if not re.fullmatch(r"v[0-9]+[.]0", version):
        raise ValueError("SALESFORCE_API_VERSION must use the format vNN.0.")
    query = (
        "SELECT CaseNumber, Status, Account.Name FROM Case "
        f"WHERE CaseNumber = '{case_number}' LIMIT 2"
    )
    records = request_json(
        "SALESFORCE_URL",
        f"/services/data/{version}/query?" + urlencode({"q": query}),
        f"Bearer {configured('SALESFORCE_ACCESS_TOKEN')}",
    )["records"]
    if len(records) != 1:
        raise ValueError("Expected exactly one accessible Salesforce case.")
    return records[0]


def assess_order(order, invoice, as_of):
    linked_orders = {item.get("sales_order") for item in invoice["items"]}
    if linked_orders != {order["name"]} or invoice["docstatus"] != 1:
        raise ValueError("Use a submitted invoice with all lines linked to this sales order.")

    fully_delivered = Decimal(str(order["per_delivered"])) >= 100
    unpaid = Decimal(str(invoice["outstanding_amount"]))
    overdue = unpaid > 0 and date.fromisoformat(invoice["due_date"]) < as_of
    if not fully_delivered:
        question = "What is the order follow-up policy for an order that is not fully delivered?"
    elif overdue:
        question = "What is the order follow-up policy for a shipped order with an overdue invoice?"
    else:
        question = (
            "What is the order follow-up policy for a shipped order without an overdue invoice?"
        )

    return {
        "as_of": as_of.isoformat(),
        "order": order["name"],
        "customer": order["customer"],
        "fully_delivered": fully_delivered,
        "invoice": invoice["name"],
        "due_date": invoice["due_date"],
        "outstanding_amount": str(unpaid),
        "currency": invoice["currency"],
        "invoice_overdue": overdue,
        "policy_question": question,
    }


def retrieve_policy(question):
    result = request_json(
        "RAG_URL",
        "/v1/query",
        f"Bearer {configured('RAG_ACCESS_TOKEN')}",
        {"workspace_id": configured("RAG_WORKSPACE_ID"), "query": question},
    )["result"]
    if result["refusal"] or not result["grounded"] or not result["citations"]:
        return {"status": "no_grounded_answer"}
    return {"status": "grounded", "answer": result["answer"], "citations": result["citations"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", help="ERPNext Sales Order name")
    parser.add_argument("--invoice", help="ERPNext Sales Invoice name")
    parser.add_argument("--case", help="Optional Salesforce case number paired by the operator")
    parser.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD")
    parser.add_argument("--with-policy", action="store_true", help="Query the existing RAG API")
    args = parser.parse_args()
    live = args.order is not None or args.invoice is not None or args.case is not None
    if live and not (args.order and args.invoice):
        parser.error("Live mode requires both --order and --invoice.")

    try:
        if live:
            order = erp_document("Sales Order", args.order)
            invoice = erp_document("Sales Invoice", args.invoice)
            case = salesforce_case(args.case) if args.case else None
        else:
            fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
            order, invoice, case = fixture["sales_order"], fixture["sales_invoice"], fixture["case"]

        as_of = args.as_of or (date.today() if live else date(2025, 2, 15))
        report = assess_order(order, invoice, as_of)
        report["records_mode"] = "live" if live else "synthetic_fixture"
        if case:
            report["crm_case"] = {
                "number": case["CaseNumber"],
                "status": case["Status"],
                "account": (case.get("Account") or {}).get("Name"),
            }
        if args.with_policy:
            report["policy"] = retrieve_policy(report["policy_question"])
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.exit(1, f"Business records demo failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
