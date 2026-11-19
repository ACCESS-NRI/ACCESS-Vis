import matplotlib.pyplot as plt

from .widget_base import WidgetMPL


class TextWidget(WidgetMPL):
    def __init__(
        self,
        lv,
        width=300,
        height=50,
        align="center",
        text_colour="black",
        background=(0, 0, 0, 0),
        **kwargs,
    ):
        """
        Overlay arbitrary and changing text onto the visualisation.

        Parameters
        ----------
        lv: lavavu.Viewer
            The viewer object to plot with.
        width: int
            Number of pixels for the width.
        height: int
            Number of pixels for the height.
        align: str
            Horizontal alignment, default "center" {'left', 'center', 'right'}
        text_colour:
            Matplotlib compatable colour.
        background:
            Matplotlib compatable colour. Default is transparent.
        scale: float
            The size of the widget, where 1.0 means it will take up the entire height of the final image.
        offset: tuple[float, float]
            The position of the widget, with (0,0) placing it in the top left, and (1,1) the bottom right.
        **kwargs:
            Remaining args will be passed to matplotlib.ax.text()
        """

        super().__init__(lv, **kwargs)
        self.width = width
        self.height = height
        self.align = align
        self.text_colour = text_colour
        self.background = (0, 0, 0, 0)
        self.bg = background
        self.text = None

    def _make_mpl(self):
        """
        Creates the figure with empty text.
        """
        fig, ax = plt.subplots(figsize=(self.width / 100, self.height / 100), dpi=100)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.set_axis_off()
        # fig.patch.set_facecolor(self.background)
        fig.patch.set_facecolor((0, 0, 0, 0))
        # Define bbox properties
        bbox_props = dict(fc=self.bg, ec=self.bg)  # , alpha=self.bg[3])
        x, y = 0.5, 0.5
        if self.align == "left":
            x = 0.0
        elif self.align == "right":
            x = 1.0
        if "fontsize" not in self.kwargs:
            self.kwargs["fontsize"] = 20
        self.text = ax.text(
            x,
            y,
            "",
            ha=self.align,
            va="center",
            color=self.text_colour,
            bbox=bbox_props,
            **self.kwargs,
        )

        return fig, ax

    def _update_mpl(self, fig, ax, text="", **kwargs):
        """
        Updates the value of the text.
        """
        self.text.set_text(text)

    def _reset_mpl(self, fig, ax, **kwargs):
        """
        Resets the text to an empty string.
        """
        self.text.set_text("")
