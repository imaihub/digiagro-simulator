from client.gui.widgets.image_view import ImageView


class DroneView(ImageView):
    """
    Image widget for displaying the live drone camera feed.

    The widget receives frames from the client controller and displays them
    scaled to the available GUI area while preserving aspect ratio.
    """

    def __init__(self) -> None:
        """
        Initialize the drone camera display.
        """
        super().__init__(placeholder_text="Drone View")