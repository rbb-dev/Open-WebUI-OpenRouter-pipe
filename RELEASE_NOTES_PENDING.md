# Release notes pending

## Behaviour changes

- **Requires Open WebUI 0.14.0** - The pipe now requires Open WebUI 0.14.0 or later and no longer works on earlier releases; the code that served them is removed. Update Open WebUI before installing this release.
- **Works with Open WebUI 0.14.0** - On Open WebUI 0.14.0 the Pipe Dashboard refused every panel, so signing up for live figures and clicking its tabs failed, and the dashboard's self-update could not load a new release. Both work again. The filters the pipe installs now declare their hooks as Open WebUI 0.14.0 requires; each one is rewritten once, on the first model-list refresh after the update.
- **Fusion panels keep the Web Tools settings** - On Open WebUI 0.14.0 the models of a Fusion panel could lose the web search and web fetch settings of the OpenRouter Web Tools filter. They get them again.
- **Removed: Synchronous tools on threads** - Open WebUI 0.14.0 runs every tool method as `async def`, so this setting had no effect. It is removed, together with the tool thread pool behind it.
