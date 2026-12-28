# Release notes pending

## Behaviour changes

- **Error messages show straight away** - When Open WebUI is set to send streamed text in larger pieces, a reply that failed could show only "The request could not be completed. See details below." until the page was reloaded. The explanation now appears at once.
- **Saved memories stay out of picture and video descriptions** - With Open WebUI's memory on, the memories were sent to image and video models as part of the description, and typing `help` to one started a generation instead of showing the help page. Both are fixed.
