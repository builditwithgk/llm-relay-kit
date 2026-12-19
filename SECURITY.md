# Security

## Reporting a problem

Please **don't open a public issue** for a security problem. Use GitHub's private reporting instead: open the repository's **Security** tab and choose **Report a vulnerability**. You will get a reply within a few days. This is a one-person project, so please be patient.

## What llm-relay-kit is, and isn't, built to protect

llm-relay-kit is meant to run **on your own computer, for you**. It listens on `127.0.0.1` only, so other machines can't reach it. Don't expose it to a network (for example with a tunnel or `0.0.0.0`): there is no login, because there is only one user.

What it does to protect you:

- **Only your own computer can talk to it.** Requests for a host name other than `127.0.0.1` or `localhost` are refused, which stops a web page you visit from reaching it through DNS rebinding.
- **The dashboard can't be driven by another web page.** Anything that changes a setting (saving a key, choosing a port) is refused unless it comes from the dashboard page itself, as JSON.
- **The dashboard loads nothing from the internet** and ships a strict content-security policy.
- **API keys are never shown back.** The page shows at most the last four characters.
- **Keeping a key from your terminal is your choice.** The **Keep this key** button copies it into `keys.json` (plain text); it is not copied otherwise.
- **A provider you add gets your prompts.** The dashboard accepts only `https` addresses (or `http` on your own computer), does not follow redirects when it asks for the model list, and a saved key stays tied to the address it was entered with. Add only services you trust.
- **Your prompts and the answers are not stored.** The local database (`llm-relay-kit.db`) keeps only the time, the model asked for, which model answered, token counts, timings and the outcome of each attempt. Not the text, and not error messages from providers.

What it does not do:

- **A key you paste into the dashboard is saved in plain text** in `keys.json` in your user folder (`~/.llm-relay-kit`), like most developer tools keep their tokens. File permissions are restricted on macOS and Linux; on Windows it relies on your user folder being private. If you'd rather not store keys on disk, set them as environment variables instead. A key in the environment always takes priority over a saved one.
- **Prompts you send go to the providers you configure.** Several free tiers may use prompts for training. Don't send private or customer data through them.
- **There is no multi-user access control.** Per-person keys and budgets are not part of this project.

## Supported versions

Only the latest release gets fixes.
