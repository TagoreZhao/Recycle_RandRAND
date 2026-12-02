# Animated presentation in Google Slides

1. Upload `01-uiuc-theme.pptx` to Google Drive.
2. Open it with Google Slides. Use File > Save as Google Slides to convert it
   if needed, then start Slideshow and check slides 2 and 5.
3. The PPTX already embeds all four GIFs. If an imported GIF is static, select
   its image and choose Replace image > Upload from computer, then select the
   matching GIF from this ZIP. This preserves the position and size.

| Slide | Position | GIF |
|---|---|---|
| 2 | Left: PDE simulation | pde_solution.gif |
| 2 | Middle: Gaussian processes | gp_animation.gif |
| 2 | Right: Portfolio optimization | portfolio_animation.gif |
| 5 | Middle: Latitude banding | latitude_banding.gif |

The slide artwork is a sharp image. Edit text/equations in the Overleaf LaTeX
project, then rebuild the PDF and PowerPoint to propagate those edits.
Animations loop through the existing saved sequence forward and backward.
The cropped GIFs fit the slide slots; they omit the original full-plot labels.
No new experiment or temporal interpolation is used in this conversion.

Google Slides supports GIF insertion. PowerPoint import can vary, so actual
Google Slides playback must be checked after upload; it was not verified in
a connected Google account during this local build.

Official guidance:
- https://support.google.com/docs/answer/97447?hl=en
- https://support.google.com/docs/answer/9310378?hl=en
