from pipeline2 import ExtractionModel

model = ExtractionModel()
model.load("extraction_model.pt")

story = """The rain had stopped an hour ago, but the streets still carried its shine. 
Arjun stood beneath the broken neon sign outside the station, rolling the coin across his knuckles again and again. 
Across the road, Vikram finally emerged from the taxi, slower than usual, his coat darkened at the shoulders.

Neither man waved.

A freight train screamed somewhere in the distance as they walked toward each other. 
The sound lingered between them longer than their footsteps did. 
Arjun smiled first, though it looked practiced. 
Vikram noticed immediately.

“You came alone,” Arjun said.

“For now.”

That answer settled badly.

Inside the station café, the ceiling fan rattled with every rotation. 
A waitress placed two untouched cups of tea between them before disappearing into the kitchen. 
Arjun kept glancing toward the entrance. 
Vikram kept noticing.

“You think they followed me?” Vikram asked quietly.

Arjun didn’t answer at first. 
Instead, he slid a folded photograph across the table. 
It showed the warehouse by the harbor completely burned out, black smoke twisting into the sky.

Vikram’s jaw tightened.

“That wasn’t supposed to happen,” he muttered.

“No,” Arjun replied. “It wasn’t.”

For the first time that night, neither of them looked away.

The lights flickered once. 
Then again.

Outside, tires screeched.

Arjun stood instantly, knocking his chair backward. 
Vikram remained seated for half a second too long before reaching into his coat. 
The café door burst open and cold air rushed in with three armed men.

Everything after that moved too quickly.

A gunshot shattered the glass display near the counter. 
The waitress screamed and dropped to the floor. 
Arjun overturned the table and dragged Vikram behind it just as another shot punched through the wall.

“You said you weren’t followed!”

“I thought I lost them!”

The words collided harder than the bullets.

Vikram fired twice toward the doorway. 
One of the men stumbled backward into the rainwater outside. 
The others kept advancing.

Arjun’s breathing had become uneven now. 
His hands shook every time he reloaded. 
Vikram noticed that too.

“You can still leave,” Vikram said suddenly.

Arjun stared at him like he hadn’t heard correctly.

“This started with me,” Vikram continued. “Not you.”

Another shot cracked overhead, spraying dust from the ceiling beams.

For a moment, Arjun almost laughed. 
After everything—the deals, the lies, the years spent building this together—that was what Vikram chose to say now.

“You really think I’d run?”

The exhaustion in his voice hurt more than the anger.

The gunfire outside slowed.

Then stopped completely.

Silence flooded the café.

Only the ceiling fan continued its crooked rhythm.

Vikram cautiously rose first, keeping his weapon aimed toward the entrance. 
One body lay motionless near the doorway. 
The other two attackers were gone.

Police sirens echoed faintly in the distance.

Arjun lowered his gun at last and leaned heavily against the counter. 
The adrenaline was fading now, leaving something emptier behind.

Vikram stepped closer.

“We survived.”

But the words felt strangely small.

Arjun looked at the burned warehouse photo still lying on the floor between broken glass and spilled tea. 
Years of work were gone. 
Friends were gone. 
Trust was probably gone too.

Outside, blue emergency lights began flashing across the wet street.

Neither man moved toward the exit."""

s2 = model.extract(story)

print(s2)