# Release notes pending

## Behaviour changes

- **Requires Open WebUI 0.14.0** - The pipe now requires Open WebUI 0.14.0 or later and no longer works on earlier releases; the code that served them is removed. Update Open WebUI before installing this release.
- **Works with Open WebUI 0.14.0** - On Open WebUI 0.14.0 the Pipe Dashboard refused every panel, so signing up for live figures and clicking its tabs failed, and the dashboard's self-update could not load a new release. Both work again. The filters the pipe installs now declare their hooks as Open WebUI 0.14.0 requires; each one is rewritten once, on the first model-list refresh after the update.
- **Fusion panels keep the Web Tools settings** - On Open WebUI 0.14.0 the models of a Fusion panel could lose the web search and web fetch settings of the OpenRouter Web Tools filter. They get them again.
- **Removed: Synchronous tools on threads** - Open WebUI 0.14.0 runs every tool method as `async def`, so this setting had no effect. It is removed, together with the tool thread pool behind it.
- **Removed: Direct Tool Servers** - Open WebUI 0.13.4 removed browser-run Direct Tool Servers in favour of its Tether app; the pipe's support for them is removed.
- **Removed: cleanup of Open WebUI 0.12 leftovers** - The pipe no longer removes, at start-up, the duplicate model and filter rows Open WebUI 0.12 left behind. An install that goes straight from Open WebUI 0.12 to 0.14.0 with this release keeps any such rows; an administrator can delete them in Workspace > Models and Workspace > Functions.
