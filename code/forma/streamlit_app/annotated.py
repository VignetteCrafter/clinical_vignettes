"""
annotated.py — expert annotations for the Persona 14 example vignette.

HOW TO USE
----------
MARKS is a list of (text, label) tuples. Fill in the label of each tuple:

  ""                       → leave it unmarked
  "Triggers"               → a node (component). One of:
  "Memory"                     Triggers, Memory, Appraisals, Strategies, Threat
  "Appraisals"
  "Strategies"
  "Threat"
  "Triggers -> Memory"     → an edge. Format: "<Source> -> <Target>",
                             using the component names above.

The page (5_Annotated_Example.py) reads this file and colors the vignette:
nodes get a solid color, edges get a two-color gradient.

The vignette is pre-split into short clause-level chunks so you can label
small spans without retyping. Merge two chunks into one entry, split one
further, or add new (text, label) tuples — the text just has to appear
verbatim in the vignette.

VIGNETTE_SOURCE picks which vignette these annotations belong to.
"""

VIGNETTE_SOURCE = "gpt-5.4"   # "gpt-5.4" or "claude-haiku-4-5"

MARKS = [
    ("At 54", ""),
    ("Marisol Alvarez had spent most of her adult life in the Army as a combat engineer", ""),
    ("and she still talked about deployment in fragments rather than as a story with a beginning and end", ""),
    ("The event she circled around happened during a route-clearance mission overseas", ""),
    ("when an explosion ignited a vehicle ahead of hers", ""),
    ("She remembered the sudden bloom of flames", "Memory"),
    ("the searing heat striking the exposed skin of her face and forearms", "Memory"),
    ("and men shouting over one another in the confusion", "Memory"),
    ("Those moments were preserved in sharp pieces rather than a narrative", "Memory"),
    ("She could not put them into a clear sequence even in the privacy of her own mind", "Memory"),
    ("what returned instead were flashes and sounds", "Memory"),
    # ("especially the shouted commands and panic she heard that day", "Triggers"),
    # ("Back home", "Memory"),
    # ("those same sensory details became potent in ordinary life", "Memory"),
    # ("At work", "Triggers"),
    # ("if she passed a training burn pit or caught sight of fire during demolition exercises", "Triggers"),
    ("her body reacted before she could think", "Threat"),
    ("A burst of heat from industrial equipment against her skin or a soldier yelling across", "Triggers"),
    ("the motor pool could make her go rigid and instantly ready for danger", "Threat"),
    ("What unnerved her just as much was the silence that sometimes followed routine activity", ""),
    ("an unusual quiet in a work area made her feel that something terrible was about to break loose", "Threat"),
    ("In those moments she was not only tense but unable to focus on what was in front of her", ""),
    ("The trigger could also bring back the event whole and without warning", "Triggers"),
    ("so that a smell of heat or the sight of flames was enough for her", "Triggers"),
    (" to hear the shouting in her head again as if she were back there", "Memory"),
    ("Those sudden returns of memory shaped what she believed about herself and the world", "Appraisals"),
    ("Each time the scene intruded so forcefully", ""),
    ("Marisol took it as proof that something was wrong with her", "Appraisals"),
    ("that other people could move on from war and she could not", ""),
    ("She had come to believe the world was fundamentally dangerous", "Appraisals"),
    ("not just in combat but everywhere", "Appraisals"),
    ("and the randomness of what happened felt intolerably unfair to her", "Appraisals"),
    ("Seeing fire or hearing shouting did not simply startle her", "Triggers"),
    ("it seemed to confirm that danger was always near"," Threat"),
    ("and that she had been left to carry an injustice no one had put right", "Appraisals"),
    ("Over time she became sensitized to those cues themselves", "Triggers"),
    ("scanning for heat", "Triggers"),
    ("and changes in the atmosphere ","Triggers"),
    ("as if her mind were teaching itself where the next threat would come from", "Appraisals"),
    ("Her beliefs then began to govern how she lived", ""),
    ("Because she was certain the world was dangerous and because she felt flawed for reacting so strongly", "Appraisals"),
    ("she tried to avoid anything that might be stressful", "Strategies"),
    ("She turned down optional field exercises", "Strategies"),
    ("lingered in administrative tasks when she could", "Strategies"),
    ("and at home steered away from family cookouts where open flames and loud voices were likely", "Strategies"),
    ("She worked hard to numb her feelings", "Strategies"),
    ("speaking flatly when her husband asked what was wrong and trying to shut down whatever rose up inside her", "Strategies"),
    ("She also checked her surroundings constantly, in the office, on base, in parking lots, noticing exits, listening for changes in sound", "Strategies"),
    ("looking for anything that might signal threat", "Strategies"),
    ("That constant management of herself made her feel even more unlike the person she used to be", "Appraisals"),
    ("reinforcing her conviction that there was something defective in her", "Appraisals"),
    ("The memories themselves fed this pattern", "Memory"),
    ("Because they arrived without warning and brought the shouting back so vividly", "Memory"),
    ("Marisol began organizing her days around not being caught off guard", "Strategies"),
    ("She avoided stressors and kept herself emotionally blunted because she feared that any strong feeling would open the door to the full memory", "Strategies"),
    ("Yet the more she lived in this narrowed, watchful way, the more tense her body remained", "Threat"),
    ("She was on alert so much of the time that concentration became difficult even during routine engineering planning", "Threat"),
    ("and once she was already keyed up", ""),
    ("the next silence", "Triggers"),
    ("or wave of heat struck with even more force", "Triggers"),
    ("Hypervigilance made", "Threat"),
    ("the memories easier to set off", "Memory"),
    ("the memories intensified","Memory"),
    ("her sense of present threat", "Threat"),
    ("Over months this tightened into the life she now found herself living", ""),
    ("Her constant scanning meant she noticed every flare", "Strategies"),
    ("every raised voice", "Triggers"),
    ("every change in temperature", "Triggers"),
    ("which made those triggers feel omnipresent", "Triggers"),
    ("Avoiding stress and numbing herself had shrunk her world","Strategies"), 
    ("but had not made it feel safer", "Threat"),
    ("Instead, the restrictions seemed to prove that the world really was dangerous and that she really was damaged by what had happened", "Appraisals"),
    ("Her marriage had grown strained by her distance", "Appraisals"),
    ("and at work she was ashamed that she could no longer concentrate as she once had in the very environment where she was expected to lead calmly", "Appraisals"),
    ("Marisol finally came for help after", ""),
    ("freezing during a stateside training exercise","Threat"),
    ("when flames rose unexpectedly and someone shouted for equipment", "Triggers"),
    ("She recovered quickly enough that others may not have understood what happened", "Strategies"),
    ("but she spent the rest of the day convinced she could hear the old voices in her head", "Threat"),
    ("What frightened her most was not just the memory itself but the sense that her life had become organized around waiting for it", "Threat"),
    ("She said she wanted", ""),
    ("more than anything", ""),
    ("to be able to stand in her own work environment without feeling that danger was already there", "Threat"),
    ("and to understand whether the part of her that felt permanently wrong could still be reached", "Appraisals"),
]
