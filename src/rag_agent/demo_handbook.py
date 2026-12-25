"""The made-up company handbook behind the public "ask" demo. Contains no real data.

The web demo shows the same text from ``frontend/src/handbook.json``; a test keeps them equal.
"""

HANDBOOK: dict[str, str] = {
    "time-off.md": (
        "Full-time employees get 20 paid vacation days (holidays) per year. Part-time employees "
        "get vacation days in proportion to their hours. You can carry over up to 5 unused "
        "vacation days into the next year. Request time off at least 2 weeks ahead, and your "
        "manager will approve or decline within 3 working days."
    ),
    "sick-leave.md": (
        "Employees get 10 paid sick days per year. Sick days can also be used to care for a "
        "sick child or parent. If you are sick, tell your manager before 9 a.m. A doctor's "
        "note is needed only when you are sick for more than 3 days in a row."
    ),
    "remote-work.md": (
        "You can work from home up to 3 days per week. Tuesday and Thursday are office days "
        "for everyone. New employees work in the office for their first 30 days. Working "
        "remotely from another country needs written approval from HR."
    ),
    "expenses.md": (
        "On a work trip, you can expense meals up to 60 dollars per day, economy flights, "
        "trains, taxis and hotels up to 200 dollars per night. Alcohol and personal shopping "
        "cannot be expensed. Send receipts within 30 days of the trip. Expenses are repaid "
        "with your next paycheque."
    ),
    "equipment.md": (
        "Every new employee gets a laptop, a monitor and a headset. You also get 400 dollars "
        "to set up a home office desk or chair. Laptops are replaced every 4 years. If your "
        "laptop is lost or stolen, report it to IT the same day."
    ),
    "parental-leave.md": (
        "New parents get 16 weeks of paid parental leave after a birth or adoption. The leave "
        "can be split into two parts and must be used within 12 months. Tell HR at least 8 "
        "weeks before the leave starts."
    ),
    "benefits.md": (
        "Health and dental insurance starts on your first day and covers your partner and "
        "children. The company matches retirement savings up to 4 percent of your salary. "
        "Each employee also has 1,000 dollars per year for courses, books and conferences."
    ),
    "it-help.md": (
        "For password resets, software or laptop problems, contact the IT help desk at "
        "helpdesk@example.com. The help desk is open Monday to Friday from 8 a.m. to 6 p.m. "
        "Urgent problems get a reply within 1 hour."
    ),
}
