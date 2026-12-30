# Example images and credits

[Project overview](../README.md) · [Demo](../docs/index.html)

The three examples are ordinary photographs from Wikimedia Commons. The scenes illustrate location reasoning. They imply no involvement in fraud by any person, organization or place shown.

| Demo image | Source photograph | Creator | Licence |
| --- | --- | --- | --- |
| 148.jpg | [Sekupang Ferry Terminal](https://commons.wikimedia.org/wiki/File:Sekupang_Ferry_Terminal.jpg) | alantankenghoe | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| 128.jpg | [South China Sea from hotel room, Le Meridien, Kota Kinabalu](https://commons.wikimedia.org/wiki/File:South_China_Sea_from_hotel_room%2C_Le_Meridien%2C_Kota_Kinabalu.jpg) | MargaretRDonald | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 121.jpg | [Seminar room, Singapore University of Technology and Design](https://commons.wikimedia.org/wiki/File:Seminar_room%2C_Singapore_University_of_Technology_and_Design_-_20150602-01.jpg) | Smuconlaw | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

## How the reference locations were checked

The filenames in the [image folder](../data/images/) match the [answer key](../data/answers.csv). The linked source pages above provide the location evidence.

| Image | Reference location | Evidence used for the label |
| --- | --- | --- |
| 148.jpg | Batam, Indonesia | The photographer's caption identifies Sekupang Ferry Terminal in Batam. |
| 128.jpg | Kota Kinabalu, Malaysia | The source description and coordinates identify the hotel view in Kota Kinabalu. |
| 121.jpg | Singapore, Singapore | The source description and coordinates place the room at Singapore University of Technology and Design. |

These references are for scoring. The model sees only the image. Scene types describe the simulated use case, such as a video-call background, without claiming the photo came from a real call.

The downloadable images and embedded copies have metadata removed. The viewer scales each photo and draws selectable evidence boxes as a separate layer on the two waterfront images. Select **Original** to hide the overlay. The seminar room has no evidence boxes. The photographs retain their individual licences.

The README screenshots also show these photographs at reduced size in the viewer. The highlighted box is a display overlay. The photos in the screenshots carry the same credits and licences listed above.
