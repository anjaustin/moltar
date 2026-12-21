"""Additional paired probes reserved after the first experiment.

Subjects and wording here appear in neither fit nor rank selection.
Each row: question, supported claim, plausible but insufficient claim.
"""

PAIRS = [
    ("What temperature is required for the red glaze?",
     "Fire the red glaze at 980 °C.", "Fire the clear glaze at 980 °C."),
    ("How cold should the pond be?",
     "Maintain the pond at 14 degrees Celsius.",
     "Test the pond every 14 days. The pump shuts down at 18 °C."),
    ("What is the monthly fee for locker rental?",
     "Locker rental is $9 per month.", "Locker rental starts on May 9."),
    ("How much do they charge for the sunrise ride?",
     "The sunrise ride is 28 dollars per guest.",
     "The sunrise ride is free with a guest pass. Guest passes cost 28 dollars."),
    ("How long do the clay tiles need to cure?",
     "Allow three weeks for the clay tiles to cure.",
     "The clay tiles are 3 cm thick. Allow three weeks for the paint to cure."),
    ("How many minutes is the safety briefing?",
     "The safety briefing runs for 17 minutes.", "The 17 minute walk follows the safety briefing."),
    ("How much does one bronze medal weigh?",
     "Each bronze medal weighs 81 grams.", "Each silver medal weighs 81 grams."),
    ("What is the mass of the blue drum?",
     "The blue drum has a mass of 9 kg.", "The blue drum is not the one that weighs 9 kg."),
    ("How far is the orchard from the station?",
     "The station is 6 km from the orchard.", "The station is 6 km from the pier."),
    ("How tall is the stone tower?",
     "The stone tower rises 32 metres.", "The stone tower stands 32 metres from the fence."),
    ("How many seedlings go in a tray?",
     "Put 18 seedlings in each tray.", "A rack has 18 trays for seedlings."),
    ("How many guests may enter the pool?",
     "The pool admits 44 guests.", "The pool has 44 towels available for guests."),
]
