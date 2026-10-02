#show title: set text(font: "Google sans", size: 20pt)
#show title: set align(center)

#set text(font: "Google sans", size: 11pt)
#show raw: set text(font: "JetBrainsMono Nerd Font")
#show link: it => underline(it)
#show link: set text(blue)

#title[Project proposal - Digital image processing]

#align(center)[#text("Gautam Bhetanabhotla (2023101032), Bhuvi (2023112015)", font: "Google sans", size: 13pt)]

#text("")

= Background

In image editing, a common task is to extract a foreground object from one image and composite it onto a different background. A direct cut-and-paste operation often produces visible seams because the intensity, illumination, and gradients of the source and target images do not match at the boundary. Although techniques such as feathering can soften the boundary, they do not ensure gradient continuity or preserve the visual structure of the target image. Poisson image editing addresses this problem by reconstructing the pasted region so that its gradients are consistent with the source while satisfying the boundary conditions imposed by the target.
#figure(
  image("images/cloning.png", width: 60%),
  caption: [
    The result of raw cutting and pasting a subject onto a different background
  ]
)

A photo editor, in the above example, would have to color grade the subjects to match the water in the background and possibly feather the masks.


= Objective - Implementing and Analyzing Poisson image editing

The paper linked #link("https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03")[here] proposes a method to seamlessly clone a subject from one image to another.

The objective of this project is to implement and analyze the Poisson image editing framework proposed in the reference paper. The implementation will solve the Poisson equation subject to appropriate boundary conditions to enable seamless transfer of image gradients between a source region and a target image. We will implement and demonstrate multiple operations described in the paper, including seamless cloning, mixed cloning, texture flattening, and seamless tiling.

#figure(
  image("images/seamless-cloning.png", width: 80%),
  caption: [
    Seamlessly cloning a subject from one background to another
  ]
)

We aim to implement the method proposed in the paper.

= Methodology

The project will implement Poisson image editing as a gradient-domain image processing technique. Given a source region $Omega$, a target image, and a guidance vector field $bold(v)$, the desired output image $f$ is obtained by minimizing the difference between the gradient of $f$ and the guidance field:

$ 
  min_f integral_Omega |nabla f - bold(v)|^2 dif x
$

The corresponding Euler-Lagrange equation is the Poisson equation:

$
  Delta f = nabla dot bold(v)
$

subject to boundary conditions obtained from the target image. 

 The method does not involve machine learning
and instead formulates image editing as a guided interpolation problem.

The implementation will reproduce the method described in the paper and will
be used to demonstrate the different image editing operations presented in
the paper, including seamless cloning, mixed cloning, texture flattening, and
seamless tiling.

#figure(
  image("images/guided-interpolation.png", width: 70%),
)



= Implementation Pipeline

1. Load the source and target images.
2. Select or obtain the source mask.
3. Align the source region with the target.
4. Construct the guidance field.
5. Discretize the Poisson equation.
6. Construct the sparse linear system.
7. Solve for the unknown pixel intensities.
8. Insert the reconstructed region into the target image.
9. Compare the result with direct cut-and-paste and OpenCV's built-in implementation.
10. Display the results through the GUI.

#v(2em)

#[
  #let spacing = 6pt
  #let radius = 4pt
  #let width = 70%
  #let inset = 10pt
  #let stroke = 1pt

  #let flowchartblock(title) = [#block(
    width: width,
    inset: inset,
    stroke: stroke,
    radius: radius,
  )[
    *#title*
  ]]

  #let arrow = [
    #v(spacing)
    ↓
    #v(spacing)
  ]

  #align(center)[
    #flowchartblock("Image editing problem")
    #arrow
    #flowchartblock("Guided interpolation")
    #arrow
    #flowchartblock("Poisson equation")
    #arrow
    #flowchartblock("Discretized Poisson solution")
    #arrow
    #flowchartblock("Image reconstruction")
    #arrow
    #flowchartblock("Seamless image editing")
  ]
]

#text("\n\n\n\n")

= Deliverables

- Mathematical and technical analysis:
  - Detailed explanation of gradient-domain image processing.
  - Derivation of the Poisson formulation.
  - Explanation of boundary conditions and the numerical solution.
  - PDF report and presentation.
- Software implementation:
  - Python implementation using NumPy and OpenCV.
  - Custom implementation of the Poisson image editing algorithm.
  - Construction and solution of the resulting sparse linear system.
- A GUI to allow users to test the functionalities exposed in the paper, which includes but is not limited to:
  - Seamless cloning
  - Mixed cloning
  - Texture flattening
  - Seamless tiling
- Experimental evaluation
  - Comparison with direct cut-and-paste.
  - Comparison between different Poisson editing modes.
  - Runtime analysis of each stage in the pipeline

Our project will be implemented only using the basic libraries mentioned above. There is one existing implementation at https://github.com/cheind/poisson-image-editing which is written in C++. We will be running performance comparisons against that as well. We will in no way be copying code from that implementation.
