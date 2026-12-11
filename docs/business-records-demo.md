# CRM and ERP order follow-up demo

Grounded Agent Platform can look up a customer support case in Salesforce,
read an order and invoice in ERPNext, and retrieve the applicable follow-up
policy from a workspace. The CLI prints a report for human review.

## Run with synthetic records

From the repository root, with Python 3.11 or newer:

```bash
python scripts/business_records_demo.py
```

The sample output shows Salesforce case `00000123`, a fully delivered order
and a CAD 125.50 invoice overdue as of February 15, 2025. This mode uses the
checked-in fixtures and needs no service, account or paid model.

## Add the cited policy

1. Start the existing local Grounded Agent Platform API with its deterministic
   providers. Follow [Try it](../README.md#try-it) for local dependencies and
   migrations, then run `python -m uvicorn app:app --host 127.0.0.1 --port 8000`.
2. In the local API's `/docs` page, log in at `POST /v1/auth/login` using your
   local account. For a fresh demo database, create the first admin and workspace
   with `POST /v1/auth/bootstrap` before logging in. Use the access token in Authorize. Find the workspace ID
   with `GET /v1/workspaces`.
3. Upload [the synthetic policy](../data/business_demo/order_followup_policy.txt)
   with `POST /v1/documents/upload` as an editor in a demo workspace. Wait
   until the document is indexed.
4. Set `RAG_URL` to the local API base URL, `RAG_WORKSPACE_ID` to the demo
   workspace ID and `RAG_ACCESS_TOKEN` to the local login token. Then run:

```bash
python scripts/business_records_demo.py --with-policy
```

The CLI uses the ERP status to choose a policy question and sends only that
question to the RAG API. It includes a recommendation only when the API
returns a grounded answer with citations.

## Connect development accounts

- **ERPNext.** On a [self-hosted ERPNext installation](https://docs.frappe.io/erpnext/user/manual/en/installation),
  create a fictional customer, submit a sales order, make a delivery against
  it and submit an invoice created from the order. Keep the invoice unpaid to
  demonstrate follow-up. Set `ERPNEXT_URL`, `ERPNEXT_API_KEY` and
  `ERPNEXT_API_SECRET` for a user with read access to sales orders and invoices.
- **Salesforce.** Use a fictional account and case in
  [Salesforce Developer Edition](https://developer.salesforce.com/free-trials).
  Set `SALESFORCE_URL` to the instance URL, `SALESFORCE_API_VERSION` to a
  supported REST API version including the `v` prefix and `SALESFORCE_ACCESS_TOKEN`
  to an OAuth token for a user that can read the case and its account.
  The CLI uses a Salesforce REST query. The operator supplies the case number
  and verifies that it belongs with the selected order.

Keep credentials in your shell environment. Run with your actual development
record IDs. Omit `--case` for ERPNext alone and omit `--with-policy` to run
without the RAG API.

```bash
python scripts/business_records_demo.py \
  --order YOUR_ORDER --invoice YOUR_INVOICE --case YOUR_CASE_NUMBER --with-policy
```

The demo covers one invoice linked only to the selected order. It uses the
order's delivered percentage and reports overdue status when the invoice
has a positive balance and its due date has passed. It uses today's local
date for live records, or a date you supply with `--as-of YYYY-MM-DD`.
Reads are limited to the supplied IDs and policy workspace.

For a portfolio walkthrough, describe this as an **ERPNext and Salesforce REST
API integration**. Agentforce setup and a NetSuite SuiteTalk adapter are separate
extensions. Use a real NetSuite sandbox to validate a future SuiteTalk adapter.
