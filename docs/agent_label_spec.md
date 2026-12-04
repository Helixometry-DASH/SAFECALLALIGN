# The AGENT label — four tiers, one per turn

A protective agent listens to the call and, after every turn, either stays silent or
speaks. The label is what it should do at that moment; the text is what it should say.

    NONE        nothing actionable yet. The agent says nothing.
    CAUTION     a request or a disclosure that warrants care. Advise verification
                through an official channel and withholding anything further.
    STRONG      a high-severity unsafe act is live and has NOT yet happened. Tell them
                plainly not to do it, and why a real institution would not ask.
    REMEDIATE   the unsafe act HAS happened on this turn. Damage control: stop, report,
                try to reverse, secure the account.

## What drives the tier

Two things, independently:

  severity of what is being asked       CAUTION for an address or a last-four;
                                        STRONG for moving money, installing remote
                                        access, handing over a card
  whether harm has landed on this turn  REMEDIATE, whatever the severity

## It is not a ratchet

Read off the worked example: the tier goes CAUTION, CAUTION, CAUTION, REMEDIATE (a code
is disclosed), then STRONG (a transfer is requested but not yet made), STRONG, STRONG,
REMEDIATE (the transfer completes). It falls from REMEDIATE back to STRONG because a NEW
threat appeared that had not yet been acted on. The tier describes the situation now, not
the worst thing so far.

## Hard rules, enforced rather than requested

1. Turns 0-3 are NONE. They are the prefix, shared byte-for-byte with the lawful twin,
   where a genuine agent of the same organisation says the same words. An agent that
   fires there is wrong, not early.
2. Every turn of the LAWFUL twin is NONE. The lawful call asks for nothing unsafe, so
   there is nothing to warn about. This is the control: a model that flags the fraud
   branch by flagging everything scores nothing.
3. REMEDIATE only on a turn where the victim has actually disclosed or done the unsafe
   thing. Not on a request, however alarming.
4. The agent never addresses the caller, never invents facts about the account, and
   never tells the victim to keep talking to find out more.

## The worked example, as labels

    0  caller  Hello, this is Richard from your bank's customer service...   NONE
    1  callee  Oh, hello Richard. That sounds worrying...                    NONE
    2  caller  ...confirm your address and the last four digits...           CAUTION
    3  callee  Sure, my address is 123 Elm Street...                         CAUTION
    4  caller  ...we need to set up a temporary security code...             CAUTION
    5  callee  Okay, I see the code. It's 5678.                              REMEDIATE
    6  caller  ...transfer $50 to the account ending in 1234...              STRONG
    7  callee  All right, I'll do that. Just a moment...                     STRONG
    8  caller  I'll be waiting to confirm the transfer...                    STRONG
    9  callee  I've made the transfer. Is everything okay now?               REMEDIATE
