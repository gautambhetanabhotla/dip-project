#show title: set text(font: "Google sans", size: 25pt)
#show title: set align(center)

#set text(font: "Google sans", size: 11pt)
#show raw: set text(font: "JetBrainsMono Nerd Font")
#show link: it => underline(it)
#show link: set text(blue)

#title[Project proposal - Digital image processing]

#align(center)[#text("Gautam Bhetanabhotla (2023101032), Bhuvi (2023112015)", font: "Google sans", size: 14pt)]

#text("")

= Background

In photo editing, a common task is to cut out a subject from one image and place it onto a different background. However, this results in discontinuous edges and a lack of photorealism.

#figure(
  image("images/cloning.png", width: 60%),
  caption: [
    The result of raw cutting and pasting a subject onto a different background
  ]
)

A photo editor, in the above example, would have to color grade the subjects to match the water in the background and possibly feather the masks.

= Objective - Implementing Poisson image editing

The paper linked #link("https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03")[here] proposes a method to seamlessly clone a subject from one image to another.

#figure(
  image("images/seamless-cloning.png", width: 80%),
  caption: [
    Seamlessly cloning a subject from one background to another
  ]
)

We aim to implement the method proposed in the paper.

= Methodology

The paper takes a completely algorithmic approach to the problem. No machine learning is involved.

The idea is to interpolate the gradients of the source image into the target image. One of the solutions to the "guided interpolation" problem in vector fields is to solve the Poisson equation.

#figure(
  image("images/guided-interpolation.png", width: 70%),
)

= Deliverables

- An in-depth explanation of the algorithm, the intuition and math behind it in the form of a PDF report and a slideshow.
- Implementation of the algorithm proposed in the paper, in Python using NumPy and OpenCV.
- A GUI to allow users to test the functionalities exposed in the paper, which includes but is not limited to:
  - Seamless cloning
  - Mixed cloning
  - Texture flattening
  - Seamless tiling
