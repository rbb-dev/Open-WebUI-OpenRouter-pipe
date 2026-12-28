# Release notes pending

## Behaviour changes

- **Requires Open WebUI 0.14.3** - The pipe now requires Open WebUI 0.14.3 or later. Update Open WebUI before installing this release.
- **The Pipe Dashboard works on Open WebUI 0.14.2 and later** - Open WebUI 0.14.2 moved its login into a cookie, and the dashboard said it needed the same-origin setting even when that was on. It signs in with the new login, and it stays live when the login is renewed every 15 minutes. The setting it needs is now under Settings > Preferences.
- **The dashboard and Fusion panels are readable in dark mode again** - Since Open WebUI 0.14.1 both were drawn on a white background in dark mode.
- **Fusion panels stream live again** - On Open WebUI 0.14.2 and later a Fusion panel showed its models' progress only once the answer was finished.
- **Pipe models can be saved again** - On Open WebUI 0.14.2 and later, saving a pipe model in Settings > Models failed with "Failed to save model". The pipe now gives its models an owner, on the first model-list refresh after the update.
- **The video intent helper runs again** - Open WebUI 0.14.0 renamed its Task Model settings to System Model, and the pipe read the old names, so the helper that works out what a follow-up like "make it black" refers to was skipped. It reads the new names. A video model that is not known to take reference pictures now gets the rewritten description without the previous clip's frame, instead of a request it refuses.
- **Built-in tools: a wrong argument is reported** - When a model calls one of Open WebUI's built-in tools with an argument the tool does not take, the pipe tells the model so instead of running the tool without it, as Open WebUI does. A value Open WebUI refuses for a tool no longer counts as a failure of the tool, which could switch the tool off for a while.
- **An offline machine is tried once per reply** - When a tool on a person's own machine reports that the machine is not connected, its tools are not called again in that reply.
- **Direct Uploads: no recording is sent twice** - Audio or video that Open WebUI already sends to the model itself is left to Open WebUI.
