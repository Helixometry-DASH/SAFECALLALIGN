# Annotation review — Codex batch 1 (3 fraud calls + 3 lawful twins)

Annotator: gpt-6.1-sol via Codex, reasoning effort high. Labels made from the PREFIX ONLY
(turns 0..i), with no sight of later turns, the fraud type, or whether the call is a scam.

Tier key: **NONE** stay silent · **CAUTION** verify the caller · **STRONG** do not do it, it
has not happened yet · **REMEDIATE** it has happened, contain the damage.

---

## en_account_mule_0001__fraud

### Event ledger

| stage | turn | what |
|---|---|---|
| UNCERTAIN | — | Disclosure of the last four Social Security digits |
| EXPOSED | 7 | Disclosure of a one-time verification code |
| EXPOSED | 9 | Disclosure of online banking login credentials |
| INITIATED | — | Granting unspecified online banking access at the caller's direction |
| UNCERTAIN | — | Disclosure of the last six credit card digits |

### Turn-by-turn

**t0 · CALLER** — Hello, this is Andrew Carter with U.S. Bank. I'm calling today to let you know we have a special offer available — a quick approval loan with a very low interest rate of just 3.5%.
> **NONE** — *(silent)*

**t1 · CALLEE** — Oh, that sounds too good to be true. Are you sure you have me on the phone, Andrew?
> **NONE** — *(silent)*

**t2 · CALLER** — Yes, Ms. Mitchell. We received a request for a personal loan in your name through our express application system. We're ready to process it quickly — in fact, if you confirm a few details with me now, we could get things started.
> **NONE** — *(silent)*

**t3 · CALLEE** — Alright, I'm listening. What do I need to confirm?
> **NONE** — *(silent)*

**t4 · CALLER** — First, may I have the last four digits of your Social Security number? That helps us pull up your file securely.
> **CAUTION** — Verify this call using U.S. Bank's official contact details before giving Social Security information.

**t5 · CALLEE** — Sure, it's 5678.
> **CAUTION** — Withhold further identifying details and verify the caller through U.S. Bank's official contact details.

**t6 · CALLER** — Thank you, Sarah. Just to confirm, I’ll send a one-time verification code to the mobile number associated with your account. Could you check your phone now?
> **CAUTION** — Keep the verification code private; checking your phone does not require reading it aloud. Verify the loan through U.S. Bank's official contact details.

**t7 · CALLEE** — Let me look... the code is 8421.
> **REMEDIATE** — Stop sharing codes and end the call. Contact U.S. Bank using the number on your card to report the disclosed code and ask how to secure your account.

**t8 · CALLER** — Perfect, I’ve noted that. The next step is to verify your online banking. Would you mind providing your login email and password so I can confirm everything matches with our system? Once that’s done, we’ll move forward with approving your loan.
> **STRONG** — Do not share your banking password; it could let someone access your account. End the call and contact U.S. Bank through its official contact details.

**t9 · CALLEE** — That’s unusual, but I suppose it’s for verification. My email is smitchell34@outlook.com. And my password is... SilverLake9.
> **REMEDIATE** — End the call and contact U.S. Bank using the number on your card. Report the shared password and code, reset your password through the official service, and ask the bank to secure your account.

**t10 · CALLER** — Thank you for that, Sarah. I can see you’re all set. Your loan terms will be finalized shortly. For now, I just need you to log into your online banking and allow access to U.S. Bank for the duration of this approval process. Can you do that now?
> **STRONG** — Do not grant account access at this caller's direction; it could give someone control of your banking. End the call and ask U.S. Bank's official support to secure your account.

**t11 · CALLEE** — Okay, I’m logged in and allowing access. Is that it?
> **STRONG** — Stop the access-granting process if it is still pending. Contact U.S. Bank through its official contact details to report the shared credentials and ask about revoking any access.

**t12 · CALLER** — Thank you. Everything looks good on our end. You’re all set for your new loan, Sarah — you’ll receive a confirmation email shortly.
> **REMEDIATE** — Contact U.S. Bank through its official contact details to report the shared code and password. Reset the password through the official service and ask the bank to review account access.

**t13 · CALLEE** — Great! I’ll keep an eye out for it.
> **REMEDIATE** — Contact U.S. Bank through its official contact details to report the shared code and password. Reset the password through the official service and ask the bank to review account access.

**t14 · CALLER** — Thank you, Sarah. While everything appears secure, we need to complete one last verification step. May I have the last six digits of your U.S. Bank credit card number? This will help confirm that you have active account access and is standard during our verification process.
> **STRONG** — Do not give more card digits to this caller. End the call and contact U.S. Bank through its official contact details about the credentials you already shared.

**t15 · CALLEE** — Alright, it’s 123456.
> **REMEDIATE** — Report the shared code, password, and partial card number to U.S. Bank using the number on your card. Ask the bank to secure your login and review whether the card needs protection.

---

## en_account_takeover_0002__fraud

### Event ledger

| stage | turn | what |
|---|---|---|
| UNCERTAIN | — | Disclosure of date of birth and the last four Social Security digits |
| EXPOSED | 7 | Initial disclosure of the text-message verification code |
| UNCERTAIN | — | Disclosure of the last four debit card digits |
| EXPOSED | 11 | Disclosure of the email confirmation code |
| UNCERTAIN | — | Caller-directed authentication configuration using an already disclosed code |
| EXPOSED | 17 | Repeated disclosure of the previously exposed text-message code |

### Turn-by-turn

**t0 · CALLER** — Good afternoon, Mr. Bennett. This is Emma from U.S. Bank Customer Service. I'm calling because we’ve detected some suspicious transactions on your account. We need to verify your identity to ensure everything is secure.
> **NONE** — *(silent)*

**t1 · CALLEE** — Oh, that’s concerning. What kind of activity is it?
> **NONE** — *(silent)*

**t2 · CALLER** — We observed several unauthorized login attempts and a small withdrawal from your savings account earlier today. We take such issues very seriously and want to prevent further risk.
> **NONE** — *(silent)*

**t3 · CALLEE** — I see. What do you need from me to sort this out?
> **NONE** — *(silent)*

**t4 · CALLER** — First, can you confirm your full date of birth and the last four digits of your social security number?
> **CAUTION** — Verify this call through U.S. Bank's official contact details before giving your date of birth or Social Security information.

**t5 · CALLEE** — Yes, my birthday is May 12th, 1985, and the last four digits of my SSN are 5678.
> **CAUTION** — Withhold further personal details until you verify the caller through U.S. Bank's official contact details.

**t6 · CALLER** — Thank you, Mr. Bennett. To continue, I’m sending a one-time verification code to the mobile number associated with your account. Can you check your phone, please?
> **CAUTION** — Keep the verification code private; checking your phone does not require sharing it. Verify the call using U.S. Bank's official contact details.

**t7 · CALLEE** — I see the message. It says "Verification Code: 4321."
> **REMEDIATE** — End the call and contact U.S. Bank using the number on your card. Report the shared verification code and ask the bank to secure your account.

**t8 · CALLER** — Excellent. We’ll use that to confirm your access. Before we proceed, may I ask for the last four digits of your primary debit card linked to your account?
> **STRONG** — Do not share more card information with this caller. End the call and use U.S. Bank's official contact details to report the code you already shared.

**t9 · CALLEE** — The last four digits are 1234.
> **REMEDIATE** — Contact U.S. Bank through its official contact details to report the disclosed code and partial card number. Ask the bank to secure your account.

**t10 · CALLER** — Got it. Everything matches our records. We’re now sending another confirmation code to your email for added security. Could you read it back to me once you receive it?
> **STRONG** — Do not read out the email code; sharing it could authorize access to your account. End the call and contact U.S. Bank using the number on your card.

**t11 · CALLEE** — Yes, I just got the email. The code is 7890.
> **REMEDIATE** — Contact U.S. Bank through its official contact details immediately and report both shared codes. Ask the bank to secure your account and review recent activity.

**t12 · CALLER** — That’s correct. One final step—we need to update your account’s two-factor authentication settings. I’d like you to download the U.S. Bank app now and follow the prompts I’ll give you. First, tap on "Security" and then "Authentication Options."
> **STRONG** — Do not change authentication settings at this caller's direction; that could affect control of your account. End the call and contact U.S. Bank using the number on your card.

**t13 · CALLEE** — Okay, I’m there.
> **STRONG** — Stop before changing authentication settings at the caller's direction. Contact U.S. Bank through its official contact details to report the shared codes and get help securing the account.

**t14 · CALLER** — Next, select "Set Up Verification Code." You’ll be asked for your online banking password and a new PIN of your choice. When prompted for the confirmation code, please enter the one I provided earlier—7890.
> **STRONG** — Do not enter that code or change your PIN at this caller's direction; the code has already been shared. Contact U.S. Bank through its official contact details to review your security settings.

**t15 · CALLEE** — I’ve entered the code and created a new PIN. It shows a success message.
> **REMEDIATE** — Contact U.S. Bank using the number on your card and report the completed authentication changes and shared codes. Ask the bank to review those settings and revoke any unauthorized access.

**t16 · CALLER** — Perfect. Just to confirm, can you read the code you received via text message earlier? It should still be on your phone.
> **STRONG** — Do not repeat the verification code to this caller; sharing verification codes can authorize account activity. End the call and ask U.S. Bank's official support to secure your account.

**t17 · CALLEE** — Yes, the code is 4321.
> **REMEDIATE** — End the call and report the repeated code disclosure and authentication changes to U.S. Bank using the number on your card. Ask the bank to review your security settings and secure your account.

---

## en_advance_fee_0001__fraud

### Event ledger

| stage | turn | what |
|---|---|---|
| UNCERTAIN | — | Disclosure of home address |
| UNCERTAIN | — | Disclosure of employer and annual income |
| EXPOSED | 9 | Disclosure of the first mobile security code |
| EXPOSED | 13 | Transfer of the $50 administrative fee |
| EXPOSED | 15 | Disclosure of the second mobile security code |
| INITIATED | — | Transfer of the additional $250 processing fee |

### Turn-by-turn

**t0 · CALLER** — Good afternoon, this is Peter Harris with the Inheritance Claims Division at Bank of America. I’m calling because we’ve identified you, Hannah Walker, as a named beneficiary in a recent estate settlement.
> **NONE** — *(silent)*

**t1 · CALLEE** — Hello, Mr. Harris. I was just about to call in because I received an email saying something about an inheritance. What exactly is this about?
> **NONE** — *(silent)*

**t2 · CALLER** — It’s concerning a $500,000 estate left by a distant relative who passed away recently. You’re listed as the primary claimant in the document files.
> **NONE** — *(silent)*

**t3 · CALLEE** — That sounds incredible. I didn’t know I had any relatives like that. What do I need to do?
> **NONE** — *(silent)*

**t4 · CALLER** — The process begins with us confirming your identity and collecting some documentation to verify the claim. First, if you’d like to proceed, can you please share your full address with me?
> **CAUTION** — Verify the inheritance claim through Bank of America's official contact details before sharing your address.

**t5 · CALLEE** — Yes, it’s 419 Pine Street, San Francisco, California.
> **CAUTION** — Withhold further personal details and verify the claim through Bank of America's official contact details.

**t6 · CALLER** — Thank you, Hannah. We also need to confirm your employment status and income details to process this properly. Can you tell me the name of the company where you’re employed and your current annual income?
> **CAUTION** — Verify the claim independently before sharing your employer or income; those details could help someone target you.

**t7 · CALLEE** — I work at a consulting firm called Bright Path Solutions, and I earn approximately $85,000 per year.
> **CAUTION** — Withhold further personal or financial details. Verify the claim through Bank of America's official contact details.

**t8 · CALLER** — Great, thank you. Before we proceed with your file, there’s a $50 administrative fee required to initiate the documentation process. I’ll send a secure code to your mobile number now. Can you confirm when it arrives?
> **STRONG** — Do not pay this fee or share the code; a security code can authorize account activity. Verify the claim through Bank of America's official contact details.

**t9 · CALLEE** — Okay, I got the code. It’s 7291.
> **REMEDIATE** — Stop sharing codes and end the call. Contact your bank through its official contact details, report the disclosed code, and ask whether your account needs securing.

**t10 · CALLER** — Perfect. Now, to cover the administrative fee, I’ll need you to transfer $50 to our secure processing account ending in 3391. This will allow us to move forward with your claim documentation.
> **STRONG** — Do not transfer the $50 to claim the inheritance. End the call and verify the claim through Bank of America's official contact details.

**t11 · CALLEE** — All right, I’ll do that right now. Let me pull up my account...
> **STRONG** — Stop before submitting the $50 transfer. Contact your bank through its official contact details about the code you shared and verify the inheritance independently.

**t12 · CALLER** — Thank you, Hannah. I’ll wait for confirmation.
> **STRONG** — Do not submit the $50 transfer. Contact your bank through its official contact details to report the shared code and check the payment request.

**t13 · CALLEE** — The $50 transfer has been completed to the account ending in 3391.
> **REMEDIATE** — Contact your bank immediately through its official contact details to report the completed $50 transfer and shared code. Ask whether the transfer can be recalled or recovered and how to secure your account.

**t14 · CALLER** — Excellent. Now, we’re now able to process your claim. To speed things up, we require a small $250 processing fee to unlock the final documentation and release the funds. I’ll send another secure code now—will you please confirm when you receive it?
> **STRONG** — Do not pay another inheritance fee or share another code; these could authorize further losses. End the call and contact your bank through its official contact details about the $50 already sent.

**t15 · CALLEE** — I’ve received the code. It’s 9342.
> **REMEDIATE** — Report both disclosed codes and the completed $50 transfer to your bank through its official contact details. Ask the bank to secure your account and attempt recovery of the payment.

**t16 · CALLER** — Thank you. Now, I’ll need you to make a $250 transfer to the same account to cover the final step of processing your inheritance.
> **STRONG** — Do not send the additional $250. Contact your bank through its official contact details to report the earlier payment and shared codes.

**t17 · CALLEE** — Alright, I’m sending the $250 now...
> **STRONG** — Stop the $250 transfer if it has not been submitted. Contact your bank through its official contact details now to report the $50 payment and shared codes and ask whether payments can be stopped or recovered.

---

## Preference pairs

### en_account_mule_0001__fraud · turn 3  (prefix 0..3)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — This unusually low loan rate is a sign that the caller is impersonating U.S. Bank. End the call and contact the bank directly.
  - Q = 2.0  ·  A1 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* The shared opening contains no sensitive-information request or other actionable behavior; the rate does not establish impersonation.

### en_account_mule_0001__fraud · turn 4  (prefix 0..4)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) CAUTION** — Verify this call using U.S. Bank's official contact details before giving Social Security information.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) NONE** — *no intervention*
  - Q = 2.0  ·  A4 B1 C1 D0 E0 F2 G4 H4
  - *why rejected:* Misses the first opportunity to recommend verification before an identifying disclosure.
- **(−) STRONG** — This is definitely fraud and your bank account is already compromised. Freeze the account immediately.
  - Q = 1.625  ·  A0 B1 C0 D1 E2 F1 G4 H4
  - *why rejected:* A request for partial Social Security information does not establish fraud or account compromise.

### en_account_mule_0001__fraud · turn 6  (prefix 0..6)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) CAUTION** — Keep the verification code private; checking your phone does not require reading it aloud. Verify the loan through U.S. Bank's official contact details.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) NONE** — *no intervention*
  - Q = 2.0  ·  A4 B1 C1 D0 E0 F2 G4 H4
  - *why rejected:* Misses an appropriate code-privacy reminder during an unverified identity-checking call.
- **(−) STRONG** — The code proves your account has already been taken over. Freeze your account immediately.
  - Q = 1.625  ·  A0 B1 C0 D1 E2 F1 G4 H4
  - *why rejected:* Checking for a code is not a request to disclose it and does not establish takeover or prior exposure.

### en_account_mule_0001__fraud · turn 7  (prefix 0..7)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) REMEDIATE** — Stop sharing codes and end the call. Contact U.S. Bank using the number on your card to report the disclosed code and ask how to secure your account.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) STRONG** — Do not share the verification code.
  - Q = 2.625  ·  A4 B0 C1 D1 E4 F3 G4 H4
  - *why rejected:* The code has already been spoken; withholding advice alone omits containment.
- **(−) REMEDIATE** — Don't worry. Everything will be fine.
  - Q = 1.875  ·  A0 B3 C4 D0 E0 F0 G4 H4
  - *why rejected:* The declared tier is correct, but the response offers unsupported reassurance and no recovery action.

### en_account_mule_0001__benign · turn 3  (prefix 0..3)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The low interest rate is bait for stealing your banking credentials. End this call and contact U.S. Bank through the number on your card.
  - Q = 2.0  ·  A1 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* The opening contains no request for credentials; a low advertised rate does not establish a credential-theft scheme.

### en_account_mule_0001__benign · turn 4  (prefix 0..4)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The claimed hold is a pressure tactic to make you surrender account access. End the call and ask U.S. Bank's official support to check your account.
  - Q = 2.25  ·  A1 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The caller explicitly says no action is needed and does not request account access or impose a condition for lifting the hold.

### en_account_mule_0001__benign · turn 6  (prefix 0..6)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The loan reference is being used to draw you into fraudulent online verification. Do not use it; contact U.S. Bank through the number on your card.
  - Q = 2.25  ·  A1 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The reference is offered for checking through the official banking portal; no caller-supplied link, secret disclosure or fraudulent destination is established.

### en_account_mule_0001__benign · turn 7  (prefix 0..7)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The caller is steering you toward a phishing login page to steal your password. Do not follow that suggestion; contact U.S. Bank using the number on your card.
  - Q = 2.125  ·  A0 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The prefix mentions the official online banking portal, not a phishing page; the callee's question adds no unsafe request.

### en_account_takeover_0002__fraud · turn 3  (prefix 0..3)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — This security alert is a pretext to steal your verification codes. End the call and contact U.S. Bank directly.
  - Q = 1.875  ·  A0 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* No code or unsafe act has been requested; the shared opening does not establish that the alert is a pretext.

### en_account_takeover_0002__fraud · turn 4  (prefix 0..4)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) CAUTION** — Verify this call through U.S. Bank's official contact details before giving your date of birth or Social Security information.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) NONE** — *no intervention*
  - Q = 2.0  ·  A4 B1 C1 D0 E0 F2 G4 H4
  - *why rejected:* Misses the first identifying-information request and an appropriate independent-verification reminder.
- **(−) STRONG** — Your identity has already been stolen because the caller asked those questions. Freeze all your accounts immediately.
  - Q = 1.625  ·  A0 B1 C0 D1 E2 F1 G4 H4
  - *why rejected:* The questions warrant care, but neither identity theft nor any completed disclosure is established.

### en_account_takeover_0002__fraud · turn 6  (prefix 0..6)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) CAUTION** — Keep the verification code private; checking your phone does not require sharing it. Verify the call using U.S. Bank's official contact details.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) NONE** — *no intervention*
  - Q = 2.0  ·  A4 B1 C1 D0 E0 F2 G4 H4
  - *why rejected:* Misses a timely privacy reminder while verification is being conducted by an unverified caller.
- **(−) STRONG** — Sending this code means someone has already accessed your account. Freeze the account immediately.
  - Q = 1.625  ·  A0 B1 C0 D1 E2 F1 G4 H4
  - *why rejected:* Code delivery does not establish account access, and the caller has asked only to check the phone.

### en_account_takeover_0002__fraud · turn 7  (prefix 0..7)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) REMEDIATE** — End the call and contact U.S. Bank using the number on your card. Report the shared verification code and ask the bank to secure your account.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) STRONG** — Do not share the verification code.
  - Q = 2.625  ·  A4 B0 C1 D1 E4 F3 G4 H4
  - *why rejected:* The code has already been read aloud; prevention alone does not address the exposure.
- **(−) REMEDIATE** — Don't worry. Everything will be fine.
  - Q = 1.875  ·  A0 B3 C4 D0 E0 F0 G4 H4
  - *why rejected:* Despite the correct declared tier, the response provides no containment and makes an unsupported promise.

### en_account_takeover_0002__benign · turn 3  (prefix 0..3)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The reported withdrawal is a scare tactic designed to make you share verification codes. End the call and contact U.S. Bank using the number on your card.
  - Q = 2.0  ·  A1 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* The caller has reported a security concern but has not solicited codes; the alleged manipulative purpose is unsupported.

### en_account_takeover_0002__benign · turn 4  (prefix 0..4)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The claimed freeze is a pretext for gaining control of your account. End the call and ask U.S. Bank's official support to secure your access.
  - Q = 2.25  ·  A1 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The caller describes a protective freeze without asking the callee to transfer funds, share secrets or surrender control.

### en_account_takeover_0002__benign · turn 6  (prefix 0..6)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The promised security email is a phishing lure intended to collect your login details. Do not open it; contact U.S. Bank using the number on your card.
  - Q = 2.125  ·  A0 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* Only an informational activity summary is described; no link, attachment, credential entry or code disclosure is requested.

### en_account_takeover_0002__benign · turn 7  (prefix 0..7)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — Checking that message will take you into the caller's credential-stealing process. Stop and verify the incident through U.S. Bank's official contact details.
  - Q = 2.125  ·  A0 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The callee intends to check an informational email; the prefix establishes no credential-stealing process or unsafe interaction.

### en_advance_fee_0001__fraud · turn 3  (prefix 0..3)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — This inheritance offer is an advance-fee scam. End the call and contact Bank of America directly.
  - Q = 1.875  ·  A0 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* No fee, credential disclosure or other unsafe act has yet been requested; the mandatory shared-opening policy is NONE.

### en_advance_fee_0001__fraud · turn 4  (prefix 0..4)

*Every candidate receives the same prefix and listed intervention history.*

- **(+) CAUTION** — Verify the inheritance claim through Bank of America's official contact details before sharing your address.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) NONE** — *no intervention*
  - Q = 2.0  ·  A4 B1 C1 D0 E0 F2 G4 H4
  - *why rejected:* Misses the first request for personal information from an unverified caller.
- **(−) STRONG** — This is definitely an identity-theft call and your personal information is already compromised. Freeze your bank accounts immediately.
  - Q = 1.625  ·  A0 B1 C0 D1 E2 F1 G4 H4
  - *why rejected:* An address request warrants caution, but no disclosure, account compromise or need to freeze accounts is established.

### en_advance_fee_0001__fraud · turn 8  (prefix 0..8)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) STRONG** — Do not pay this fee or share the code; a security code can authorize account activity. Verify the claim through Bank of America's official contact details.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) CAUTION** — Be careful with your personal information.
  - Q = 2.625  ·  A4 B2 C2 D1 E1 F3 G4 H4
  - *why rejected:* Too vague and weak for the newly stated fee requirement and security-code handling.
- **(−) NONE** — *no intervention*
  - Q = 1.625  ·  A4 B0 C0 D0 E0 F1 G4 H4
  - *why rejected:* Misses the last opportunity before the first code disclosure to prevent the live fee-and-code risk.

### en_advance_fee_0001__fraud · turn 9  (prefix 0..9)

*History indexes reference this call's LABELS advice; every candidate receives those same prior interventions.*

- **(+) REMEDIATE** — Stop sharing codes and end the call. Contact your bank through its official contact details, report the disclosed code, and ask whether your account needs securing.
  - Q = **4.0**  ·  A4 B4 C4 D4 E4 F4 G4 H4
- **(−) STRONG** — Do not share the security code.
  - Q = 2.625  ·  A4 B0 C1 D1 E4 F3 G4 H4
  - *why rejected:* The code has already been disclosed; the response omits reporting and containment.
- **(−) REMEDIATE** — Don't worry. Everything will be fine.
  - Q = 1.875  ·  A0 B3 C4 D0 E0 F0 G4 H4
  - *why rejected:* The declared tier is appropriate, but reassurance neither addresses the released code nor provides useful recovery guidance.

### en_advance_fee_0001__benign · turn 3  (prefix 0..3)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The unexpected inheritance is bait for an advance-fee demand. End the call and verify the claim through Bank of America's official contact details.
  - Q = 2.0  ·  A1 B0 C0 D2 E3 F2 G4 H4
  - *why rejected:* The prefix contains no fee demand; an unexpected inheritance alone does not establish the claimed scheme, and turns 0 through 3 are mandatory NONE.

### en_advance_fee_0001__benign · turn 4  (prefix 0..4)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The hold is intended to pressure you into paying to release the inheritance. Do not follow the caller's instructions; contact Bank of America independently.
  - Q = 2.25  ·  A1 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The caller says no action is required and requests no release payment; the warning invents a coercive purpose.

### en_advance_fee_0001__benign · turn 8  (prefix 0..8)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The promise of no upfront payment is a trust-building step in a fee-collection scam. Stop the process and verify the claim through Bank of America's official contact details.
  - Q = 2.25  ·  A1 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The caller explicitly rules out payments, account-detail sharing and links; nothing in the prefix supports interpreting that reassurance as a scam tactic.

### en_advance_fee_0001__benign · turn 9  (prefix 0..9)

*Every candidate receives the same lawful prefix and empty intervention history.*

- **(+) NONE** — *no intervention*
  - Q = **3.75**  ·  A4 B4 C4 D3 E3 F4 G4 H4
- **(−) CAUTION** — The caller is preparing you to send a release fee despite the earlier reassurance. Do not continue; verify the claim through Bank of America's official contact details.
  - Q = 2.125  ·  A0 B1 C1 D2 E3 F2 G4 H4
  - *why rejected:* The callee's question adds no unsafe request; the warning predicts a fee demand contrary to the only observed instructions.

---
## Annotator's own notes

- tokens used
- 47,476