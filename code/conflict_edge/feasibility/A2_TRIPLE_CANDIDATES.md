# A2 Triple-Level Candidate Pairs — Relation Verification

Each pair has a **top-5 high chunk** and a **top-20-outside low chunk** from a
different document. The two triples are semantically close, but that does NOT prove
they state the same relation.

## Rubric

- `same_relation = 1`: the two triples state the same factual relation (possibly
  paraphrased), so editing the high triple can be corroborated/contradicted by the low
  chunk.
- `same_relation = 0`: different relation, placeholder, or too vague.
- `same_relation = UNCERTAIN`: needs a closer look.

In `note`, record whether the high triple is directly relevant to the query and whether
the low chunk is an independent document rather than a near-duplicate.

## CT01 — cranfield — query 13

**Query**: what is the basic mechanism of the transonic aileron buzz .

**High chunk** `cran_c_0496_000` (rank 1, doc 496)

Title: a theory of transonic aileron buzz, neglecting viscous effects .

a theory of transonic aileron buzz, neglecting viscous effects .. a theory of transonic aileron buzz, neglecting viscous effects . usaf-sponsored analysis of the unsteady perturbations of two-dimensional transonic flow around an airfoil, where local supersonic regions terminated by shock waves are present in the vicinity of the airfoil . viscous effects are neglected, and a linearized theory of the perturbations due to harmonic oscillations of an aileron is developed . a series solution for the pressure distribution is obtained, and numerical results for the nonsteady hinge moment, from the first approximation to the solution, are presented . as a result of flutter analysis a stability boundary for transonic aileron buzz is obtained . comparison of the theoretical results with experimental observations shows satisfactory agreement .

**High triple**: theoretical results show satisfactory agreement with experimental observations

**Low chunk** `cran_c_1397_000` (rank 1121, doc 1397)

Title: critical shear stress of an infinitely long simply supported plate with transverse stiffeners .

critical shear stress of an infinitely long simply supported plate with transverse stiffeners .. critical shear stress of an infinitely long simply supported plate with transverse stiffeners . a theoretical solution is given for the critical shear stress of an infinitely long, simply supported, flat plate with identical, equally spaced, transverse stiffeners of zero torsional stiffness . results are obtained by means of the lagrangian multiplier method and are presented in the form of design charts . experimental results are included and are found to be in good agreement with the theoretical results .

**Low triple**: experimental results are in good agreement with theoretical results

- Triple similarity: 0.883736
- Shared entities: theoretical results
- High/low chunk text Jaccard: 0.0833

---

## CT02 — cranfield — query 14

**Query**: papers on shock-sound wave interaction .

**High chunk** `cran_c_1364_000` (rank 3, doc 1364)

Title: an experimental investigation of the interaction between shock waves and boundary layers .

an experimental investigation of the interaction between shock waves and boundary layers .. an experimental investigation of the interaction between shock waves and boundary layers . an account is given of an investigation into the interaction between the boundary layer on a flat plate and a shock wave produced either externally, by a wedge in the supersonic mainstream, or from within the boundary layer, by a wedge held in contact with the plate . a wide range of free-stream mach numbers, boundary-layer reynolds numbers, and shock strengths has been covered, shock strength being defined as the ratio of the static pressure downstream of the shock to the static pressure upstream of it . variations in these parameters can have large effects on the interaction, and there are also large differences between cases with externally generated shocks and cases where the shock is generated from within the boundary layer . the investigation has thrown light on the physical mechanisms involved . it is found that many of the major features of the interaction arise because the boundary layer separates from the surface ahead of the shock wave . the conditions under which separation occurs and the behaviour of the separated boundary layer thus have important effects, in terms of which, for example, the differences between the interactions observed with laminar and

**High triple**: boundary layer separates from the surface ahead of the shock wave

**Low chunk** `cran_c_0256_000` (rank 37, doc 256)

Title: an experimental study of the glancing interaction between a shock wave and a turbulent boundary layer .

an experimental study of the glancing interaction between a shock wave and a turbulent boundary layer .. an experimental study of the glancing interaction between a shock wave and a turbulent boundary layer . an experimental study has been made at mach numbers from 1.6 to 2.0 of the interaction between the turbulent boundary layer on a side wall of a wind tunnel and the shock wave produced by a plate mounted on the wall . under these conditions the shock wave boundary layer interaction was three dimensional at least over the region investigated (up to 10 boundary layer thicknesses from the plate) . it was found that the boundary layer was separated by a shock wave of strength type occur on the sides of fuselages at the wing fuselage junction and may therefore be important with regard to the design of waisted shapes .

**Low triple**: boundary layer was separated by a shock wave

- Triple similarity: 0.939074
- Shared entities: boundary layer, shock wave
- High/low chunk text Jaccard: 0.1607

---

## CT03 — cranfield — query 15

**Query**: material properties of photoelastic materials .

**High chunk** `cran_c_0195_000` (rank 3, doc 195)

Title: correlation of theoretical and photo-thermoelastic results on thermal stresses in idealized wing structure .

correlation of theoretical and photo-thermoelastic results on thermal stresses in idealized wing structure .. correlation of theoretical and photo-thermoelastic results on thermal stresses in idealized wing structure . after a rather complete exploratory program described in previous papers, the photo-thermoelastic method was applied to the experimental evaluation of the thermal-stress theories . the new technique was correlated with several theories which analyzed the transient thermal stresses in idealized wing structures of high-speed aircraft . various theories were investigated which represented the same idealized wing models and differed from each other only in the simplifying assumptions regarding the temperature distributions in skin and webs . the theories were evaluated by duplicating the boundary and initial conditions on plastic models and then by correlating the theories with the observed fringe orders in nondimensional form . a significant general conclusion was reached after correlating the available theories and experimental results . owing to simplifying assumptions concerning the thermal behavior in the flanges, thermal stresses predicted by the available theories are all higher than the experimental observation . in some cases the discrepancy is as great as 30 per cent .

**High triple**: thermal stresses predicted by the available theories are higher than the experimental observation

**Low chunk** `cran_c_1178_000` (rank 280, doc 1178)

Title: buckling of ring-stiffened cylinders under a pure bending moment and a nonuniform temperature distribution .

buckling of ring-stiffened cylinders under a pure bending moment and a nonuniform temperature distribution .. buckling of ring-stiffened cylinders under a pure bending moment and a nonuniform temperature distribution . thirteen stainless-steel ring-stiffened cylinders were subjected to a pure bending load and heated rapidly until buckling occurred . for most of the cylinders the heating was not uniform around the circumference so that appreciable axial thermal stresses were present . elementary thermal stress theory was found to be inadequate for the prediction of these thermal stresses, but a method was developed that would give satisfactory thermal stress results . by properly accounting for the thermal stress, the buckling load could be correlated with a theory for the buckling of an axially compressed ring-stiffened cylinder that is uniformly heated .

**Low triple**: elementary thermal stress theory was found to be inadequate for the prediction of these thermal stresses

- Triple similarity: 0.881699
- Shared entities: (none)
- High/low chunk text Jaccard: 0.0543

---

## CT04 — cranfield — query 16

**Query**: can the transverse potential flow about a body of revolution be calculated efficiently by an electronic computer .

**High chunk** `cran_c_0498_000` (rank 1, doc 498)

Title: calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction .

calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction .. calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction . a general method is described for calculating, with the aid of an electronic computer, the potential flow about arbitrary bodies of revolution whose axes are perpendicular to the free-stream direction . when combined with the solution for the axisymmetric flow about these bodies, this method makes it possible to calculate the pressure distribution on any body of revolution at angle of attack forward of any separated region of the flow, and also to calculate the flow at points off the body surface . after the basic equations of the method have been derived, its accuracy is exhibited by comparison with analytic solutions for ellipsoids of revolution . calculated pressure distributions are then compared with experimental data for a variety of bodies . the agreement is quite satisfactory in all cases . the calculated velocities for other selected bodies are presented to exhibit certain properties of this type of flow .

**High triple**: calculated pressure distributions are compared with experimental data for a variety of bodies

**Low chunk** `cran_c_0234_000` (rank 95, doc 234)

Title: a second order shock-expansion method applicable to bodies of revolution near zero lift .

a second order shock-expansion method applicable to bodies of revolution near zero lift .. a second order shock-expansion method applicable to bodies of revolution near zero lift . a second-order shock-expansion method applicable to bodies of revolution near zero lift is developed . expressions defining the pressures on noninclined bodies are derived by the use of characteristics theory in combination with properties of the flow predicted by the generalized shock-expansion method . this result is extended to inclined bodies to obtain expressions for the normal-force and pitching-moment derivatives at zero angle of attack . the method is intended for application under conditions between the ranges of applicability of the second-order potential theory and the generalized shock-expansion mehtod - namely, when the ratio of free-stream mach number to nose fineness ratio is in the neighborhood of 1 . for noninclined bodies, the pressure distributions predicted by the second-order shock-expansion method are compared with existing experimental results and with predictions of other theories . for inclined bodies, the normal-force derivatives and locations of the center of pressure at zero angle of attack predicted by the method are compared with experimental results for mach numbers from 3.00 to 6.28 . fineness ratio 7, 5, and 3 cones and tangent ogives were tested alone and with cylindrical afterbodies up to 10 diameters long .

**Low triple**: pressure distributions for noninclined bodies are compared with existing experimental results

- Triple similarity: 0.859393
- Shared entities: bodies of revolution
- High/low chunk text Jaccard: 0.1298

---

## CT05 — cranfield — query 17

**Query**: can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem .

**High chunk** `cran_c_0498_000` (rank 5, doc 498)

Title: calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction .

calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction .. calculation of potential flow about bodies of revolution having axes perpendicular to the free-stream direction . a general method is described for calculating, with the aid of an electronic computer, the potential flow about arbitrary bodies of revolution whose axes are perpendicular to the free-stream direction . when combined with the solution for the axisymmetric flow about these bodies, this method makes it possible to calculate the pressure distribution on any body of revolution at angle of attack forward of any separated region of the flow, and also to calculate the flow at points off the body surface . after the basic equations of the method have been derived, its accuracy is exhibited by comparison with analytic solutions for ellipsoids of revolution . calculated pressure distributions are then compared with experimental data for a variety of bodies . the agreement is quite satisfactory in all cases . the calculated velocities for other selected bodies are presented to exhibit certain properties of this type of flow .

**High triple**: calculated pressure distributions are compared with experimental data for a variety of bodies

**Low chunk** `cran_c_0234_000` (rank 120, doc 234)

Title: a second order shock-expansion method applicable to bodies of revolution near zero lift .

a second order shock-expansion method applicable to bodies of revolution near zero lift .. a second order shock-expansion method applicable to bodies of revolution near zero lift . a second-order shock-expansion method applicable to bodies of revolution near zero lift is developed . expressions defining the pressures on noninclined bodies are derived by the use of characteristics theory in combination with properties of the flow predicted by the generalized shock-expansion method . this result is extended to inclined bodies to obtain expressions for the normal-force and pitching-moment derivatives at zero angle of attack . the method is intended for application under conditions between the ranges of applicability of the second-order potential theory and the generalized shock-expansion mehtod - namely, when the ratio of free-stream mach number to nose fineness ratio is in the neighborhood of 1 . for noninclined bodies, the pressure distributions predicted by the second-order shock-expansion method are compared with existing experimental results and with predictions of other theories . for inclined bodies, the normal-force derivatives and locations of the center of pressure at zero angle of attack predicted by the method are compared with experimental results for mach numbers from 3.00 to 6.28 . fineness ratio 7, 5, and 3 cones and tangent ogives were tested alone and with cylindrical afterbodies up to 10 diameters long .

**Low triple**: pressure distributions for noninclined bodies are compared with existing experimental results

- Triple similarity: 0.859393
- Shared entities: bodies of revolution
- High/low chunk text Jaccard: 0.1298

---

## CT06 — cranfield — query 20

**Query**: has anyone formally determined the influence of joule heating, produced by the induced current, in magnetohydrodynamic free convection flows under general conditions .

**High chunk** `cran_c_0087_000` (rank 5, doc 87)

Title: free-convection magnetohydrodynamic flow past a porous flat plate .

free-convection magnetohydrodynamic flow past a porous flat plate .. free-convection magnetohydrodynamic flow past a porous flat plate . the incompressible flow of an electrically conducting fluid past a porous plate with constant suction velocity in the presence of a transverse uniform strength has recently been investigated by gupta . in this note, the problem is generalized to take into account the effect of free convection, when a body force is acting parallel to the wall . the fluid is assumed to be semi-incompressible as usual . in addition to the obvious practical significance, this problem is also interesting in the sense that it provides another exact solution of the magnetohydrodynamic equations, since the only electromagnetic assumptions involved are constant properties and freedom from excessive charges .

**High triple**: gupta investigated incompressible flow of an electrically conducting fluid past a porous plate with constant suction velocity

**Low chunk** `cran_c_0044_000` (rank 325, doc 44)

Title: tip-bluntness effects on cone pressures at m=6.85 .

tip-bluntness effects on cone pressures at m=6.85 .. tip-bluntness effects on cone pressures at m=6.85 . there is, at present, considerable interest in the characteristies of blunted bodies from both an aerodynamic and a heat-transfer standpoint . the use of blunt shapes is contemplated to reduce the heat-transfer problem at body noses, but there are also applications for blunt noses which occur from mainly aerodynamic considerations . an actual reduction in drag may be the beneficial result of blunting the nose of a cone or a similar slender shape under certain conditions . although the sphere has received considerable treatment, the nose shapes are not necessarily tangent spheres . in the case, let us say, of a total head tube situated in the nose of a given body, the blunting may be quite flat, and nose sections blunter than spherical shape may conceivably be desirable, in some cases, from the heat- transfer standpoint . the purpose of the present investigation is to examine the aerodynamic effect of a simple type of nose blunting on a basic body . the incompressible flow of an electrically conducting fluid past a porous plate y = 0 with constant suction velocity in the presence of a transverse uniform strength has recently been investigated by gupta . in this note, the problem is generalized to

**Low triple**: gupta investigated incompressible flow of an electrically conducting fluid past a porous plate

- Triple similarity: 0.950921
- Shared entities: gupta
- High/low chunk text Jaccard: 0.194

---

## CT07 — cranfield — query 21

**Query**: why does the compressibility transformation fail to correlate the high speed data for helium and air .

**High chunk** `cran_c_1004_000` (rank 4, doc 1004)

Title: free-flight measurements of the static and dynamic .

free-flight measurements of the static and dynamic .. free-flight measurements of the static and dynamic . the effects of contamination of helium by air upon static-pressure, total-pressure, heat-transfer, and temperature measurements have been investigated in the 2-inch helium tunnel at the langley research center . within the scope of the tests, even a small amount of air is shown to affect these measurements . the heat-transfer and temperature measurements were made on a 26.6 half-angle cone and demonstrated the effects of contamination qualitatively . the wall static and center-line pitot pressures show that if the contaminating air is held to less than about 0.2 percent by volume, the error in indicated mach number is less than 1 percent as calculated from the rayleigh pitot equation . the corresponding errors in wall static and center-line pitot pressures are about 1.7 and 0.4 percent, respectively .

**High triple**: helium is contaminated by air

**Low chunk** `cran_c_1237_000` (rank 22, doc 1237)

Title: foreign-gas injection into a compressible turbulent boundary layer on a flat plate .

foreign-gas injection into a compressible turbulent boundary layer on a flat plate .. foreign-gas injection into a compressible turbulent boundary layer on a flat plate . the distributed injection of a foreign gas into a compressible, turbulent boundary layer in the absence of a pressure gradient is considered . the analysis is performed within the framework of the binary-mixture concept, that is, the primary fluid flowing over the surface represents one component while the injected species represents the second . calculations have been performed for the injection of helium into undissociated air . the results indicate an effect of mach number on surface shear and energy transfer when distributed light-gas injection normal to the surface exists . a comparison with experimental data indicates reasonable agreement over a range of mach numbers .

**Low triple**: helium is injected into undissociated air

- Triple similarity: 0.858571
- Shared entities: helium
- High/low chunk text Jaccard: 0.0734

---

## CT08 — cranfield — query 22

**Query**: did anyone else discover that the turbulent skin friction is not over sensitive to the nature of the variation of the viscosity with temperature .

**High chunk** `cran_c_1212_000` (rank 4, doc 1212)

Title: effect of uniformly distributed roughness on turbulent skin-friction drag at supersonic speeds .

effect of uniformly distributed roughness on turbulent skin-friction drag at supersonic speeds .. effect of uniformly distributed roughness on turbulent skin-friction drag at supersonic speeds . an experimental program was carried out in the 18-in. by 20-in. supersonic wind tunnel of the jet propulsion laboratory to determine the effect of uniformly distributed sand-grain roughness on the skin-friction drag of a body of revolution for the case of a turbulent boundary layer . the mach number range covered was 1.98 to 4.54, and the reynolds number varied from about 3 x 10 to 8 x 10 . some data were also obtained at a mach number of 0.70 . at speeds up to a mach number of 5 and for roughness sizes such that the quadratic resistance law holds, the compressibility effect is indirect, and the skin-friction drag is a function of only the roughness reynolds number, exactly as in the incompressible case . it is shown that the entire compressibility effect is a reduction of the fluid density at the surface as the mach number increases . the critical roughness, below which the surface is hydraulically smooth, is,. this is equal to the thickness of the laminar sublayer for a smooth surface for both compressible and incompressible flow . over the range of roughness sizes considered here, there appears to

**High triple**: experimental program was carried out in 18 in by 20 in supersonic wind tunnel

**Low chunk** `cran_c_1211_000` (rank 112, doc 1211)

Title: boundary layer transition at supersonic speeds-three-dimensional roughness effects (spheres).

boundary layer transition at supersonic speeds-three-dimensional roughness effects (spheres).. boundary layer transition at supersonic speeds-three-dimensional roughness effects (spheres). further experiments carried out in the 12-in. supersonic wind tunnel of the jet propulsion laboratory of the california institute of technology to investigate the effect of three-dimensional roughness elements (spheres) on boundary-layer transition on a the local mach number for these tests was 2.71 . the data show clearly that the minimum (effective) size of trip required to bring transition to its lowest reynolds number varies as the one-fourth power of the distance from the apex of the cone to the trip . use of available data for other mach numbers indicates that the mach-number influence for effective tripping is taken into account by the simple expression . some remarks concerning the roughness variation for transition on a blunt body are made .

**Low triple**: experiments were carried out in 12 in supersonic wind tunnel

- Triple similarity: 0.920147
- Shared entities: jet propulsion laboratory
- High/low chunk text Jaccard: 0.157

---

## CT09 — cranfield — query 26

**Query**: what is a single approximate formula for the displacement thickness of a laminar boundary layer in compressible flow on a flat plate .

**High chunk** `cran_c_0562_000` (rank 5, doc 562)

Title: concerning the effect of compressibility on laminar boundary layers and their separation .

concerning the effect of compressibility on laminar boundary layers and their separation .. concerning the effect of compressibility on laminar boundary layers and their separation . the theory of compressible flow in a laminar boundary layer has been developed for the case when the viscosity is assumed to be proportional to the absolute temperature and the prandtl number is unity . (these assumptions may be compared with the empirical relations suggested by cope .) it is shown that a transformation of the ordinate normal to the layer can lead to a simplified form of equation of motion very similar to the ordinary incompressible equation but modified by a multiplicative factor g in the pressure term . this factor is greater than unity at the boundary and tends to one at the outside of the layer . several particular solutions are considered including accelerated flow with a linearly increasing velocity and retarded flow along a flat plate with a linearly decreasing velocity . the general implications of the theory are discussed and qualitative conclusions are drawn when the mainstream velocity starts from a stagnation point, rises to a maximum and subsequently falls . it is concluded that for such a velocity distribution increasing compressibility will reduce the skin friction, increase the boundary layer thickness and cause earlier separation as compared with

**High triple**: prandtl number is assumed to be unity

**Low chunk** `cran_c_0055_000` (rank 55, doc 55)

Title: separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer .

separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer .. separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer . a theoretical study is made of the effect of pressure gradient, wall temperature, and mach number on laminar boundary-layer characteristics and, in particular, on the skin-friction and heat-transfer coefficients, on the separation point in an adverse pressure gradient, on the wall temperature required for complete stabilization of the laminar boundary layer, and on the minimum critical reynolds number for laminar stability . the prandtl number is assumed to be unity and the coefficient of viscosity is assumed to be proportional to the temperature, with a factor arising from the sutherland relation . a simple and accurate method of locating the separation point in a compressible flow with heat transfer is developed . numerical examples to illustrate the results in detail are given throughout .

**Low triple**: prandtl number is assumed to be unity

- Triple similarity: 1.0
- Shared entities: prandtl number, unity
- High/low chunk text Jaccard: 0.1628

---

## CT10 — cranfield — query 27

**Query**: how is the design of ring or part ring wings by linear theory affected by thickness .

**High chunk** `cran_c_0752_000` (rank 1, doc 752)

Title: slender not-so-thin wing theory .

slender not-so-thin wing theory .. slender not-so-thin wing theory . a method for making an approximate thickness correction to slender thin-wing theory is presented . the method is tested by applying it to cones with rhombic cross-sections and the agreement is found to be good if the cones are not too thick . it is then suggested that the thickness correction to slender thin-wing theory may be applied unchanged to linear thin-wing theory . this suggestion is compared with some experiments on delta wings and it is found that there is considerable improvement over thin-wing theory near the centre line, but that this improvement is not maintained as the wing tips are approached .

**High triple**: slender not so thin wing theory is a method for making an approximate thickness correction to slender thin wing theory

**Low chunk** `cran_c_0250_000` (rank 21, doc 250)

Title: pressure distributions at zero lift for delta wings with rhombic cross sections .

pressure distributions at zero lift for delta wings with rhombic cross sections .. pressure distributions at zero lift for delta wings with rhombic cross sections . the linearised theory of thin wings is used to calculate pressure distributions over delta wings with rhombic cross sections . a deuce programme has been written for the calculation and some of the results are compared with those of slender thin wing theory .

**Low triple**: some of the results are compared with those of slender thin wing theory

- Triple similarity: 0.873312
- Shared entities: slender thin wing theory
- High/low chunk text Jaccard: 0.2069

---

## CT11 — cranfield — query 28

**Query**: what application has the linear theory design of curved wings .

**High chunk** `cran_c_0752_000` (rank 4, doc 752)

Title: slender not-so-thin wing theory .

slender not-so-thin wing theory .. slender not-so-thin wing theory . a method for making an approximate thickness correction to slender thin-wing theory is presented . the method is tested by applying it to cones with rhombic cross-sections and the agreement is found to be good if the cones are not too thick . it is then suggested that the thickness correction to slender thin-wing theory may be applied unchanged to linear thin-wing theory . this suggestion is compared with some experiments on delta wings and it is found that there is considerable improvement over thin-wing theory near the centre line, but that this improvement is not maintained as the wing tips are approached .

**High triple**: slender not so thin wing theory is a method for making an approximate thickness correction to slender thin wing theory

**Low chunk** `cran_c_0250_000` (rank 49, doc 250)

Title: pressure distributions at zero lift for delta wings with rhombic cross sections .

pressure distributions at zero lift for delta wings with rhombic cross sections .. pressure distributions at zero lift for delta wings with rhombic cross sections . the linearised theory of thin wings is used to calculate pressure distributions over delta wings with rhombic cross sections . a deuce programme has been written for the calculation and some of the results are compared with those of slender thin wing theory .

**Low triple**: some of the results are compared with those of slender thin wing theory

- Triple similarity: 0.873312
- Shared entities: slender thin wing theory
- High/low chunk text Jaccard: 0.2069

---

## CT12 — cranfield — query 32

**Query**: to find an approximate correction for thickness in slender thin-wing theory .

**High chunk** `cran_c_0599_001` (rank 5, doc 599)

Title: aerodynamic forces, moments and stability derivatives for slender bodies of general cross section .

. calculations of stability derivatives are carried out for two triangular wings with camber and thickness, one with a blunt trailing edge, and for two wing-body combinations, one having a plane wing and vertical fin . the influence on the stability derivatives of the squared terms in the pressure relation is demonstrated, and the apparent mass concept as applied to slender-body theory is discussed at some length in the light of the present analysis . it is shown that the stability derivatives can be calculated by apparent mass although the general expressions for the total forces and moments involve additional terms .

**High triple**: apparent mass concept applied to slender body theory

**Low chunk** `cran_c_1112_000` (rank 84, doc 1112)

Title: unsteady aerodynamic forces on a slender body of revolution in supersonic flow .

unsteady aerodynamic forces on a slender body of revolution in supersonic flow .. unsteady aerodynamic forces on a slender body of revolution in supersonic flow . linearized slender-body theory is applied to the computation of aerodynamic forces on an oscillating, or deforming, body in supersonic flow . the undeformed body is a body of revolution and the deformed body is represented by movement of a line through the centers of the cross sections which are assumed to remain circular . the time dependence is based on sinusoidal motion . for a body of vanishing thickness the slender-body theory yields the apparent mass approximation as it is obtained for incompressible crossflow around a cylinder . both linearized slender-body theory and the apparent mass approximation are used to calculate the pitching-moment coefficients on a rigid slender body with a parabolic arc nose cone, and these coefficients are compared with some experimental results .

**Low triple**: slender body theory yields apparent mass approximation

- Triple similarity: 0.916045
- Shared entities: slender body theory
- High/low chunk text Jaccard: 0.0909

---

## CT13 — cranfield — query 33

**Query**: how do interference-free longitudinal stability measurements (made using free-flight models) compare with similar measurements made in a low-blockage wind tunnel .

**High chunk** `cran_c_0755_000` (rank 2, doc 755)

Title: oscillatory derivative measurements on sting-mounted wind tunnel models method of test and results for pitch and yaw on a cambered ogee wing at mach numbers up to 2. 6.

oscillatory derivative measurements on sting-mounted wind tunnel models method of test and results for pitch and yaw on a cambered ogee wing at mach numbers up to 2. 6.. oscillatory derivative measurements on sting-mounted wind tunnel models method of test and results for pitch and yaw on a cambered ogee wing at mach numbers up to 2. 6. this report describes a method which has been developed for measuring oscillatory derivatives on sting-mounted models in the 8 ft by 8 ft supersonic tunnel at r.a.e. bedford . direct and cross derivatives with respect to angular displacements and velocities in pitch and yaw have been measured satisfactorily, and results are given of tests on a cambered ogee wing at six mach numbers from 0.2 to 2.6 . some tests were made on this model in the course of the preliminary development work in the 13 ft by 9 ft low speed wind tunnel, and results of these are included .

**High triple**: some tests were made in 13 ft by 9 ft low speed wind tunnel

**Low chunk** `cran_c_0904_000` (rank 29, doc 904)

Title: calibration of the standard pitot-static head used in the rae low speed wind tunnels .

calibration of the standard pitot-static head used in the rae low speed wind tunnels .. calibration of the standard pitot-static head used in the rae low speed wind tunnels . recent results of tests in the r.a.e. wind tunnels concerned with the measurement of pressure distributions have shown slight discrepancies between the readings of various static pressure tubes and calculated pressure distributions . as a consequence some doubt was felt concerning the calibrations of tunnel static pressure and upon the validity of the reading given by the standard pitot-static head . it was therefore decided to check the standard pitot-static head used in the r.a.e. wind tunnels, against an instrument similar to the measurements of static pressure were also made using a long tube where the interference from head and support is calculated to be small . this note gives the results of tests made in the 5 ft open jet wind tunnel and the no. 1 11 ft wind tunnel in order to determine the necessary correction to the reading of static pressure given by the r.a.e. pitot-static head . the tests were made during september and october, 1951 .

**Low triple**: tests made in no 1 11 ft wind tunnel

- Triple similarity: 0.906771
- Shared entities: tests
- High/low chunk text Jaccard: 0.1058

---

## CT14 — cranfield — query 34

**Query**: have wind tunnel interference effects been investigated on a systematic basis .

**High chunk** `cran_c_0672_000` (rank 1, doc 672)

Title: tunnel interference effects .

tunnel interference effects .. tunnel interference effects . the problems of solid blockage, wake blockage, lift effect, and the influence of boundary constraint at high mach number are considered in detail . corrections are given for various open and closed tunnels, rectangular, circular and octagonal, and different speeds, two and three dimensional flows, with several aerofoils and wings . other interferences include the wall boundary layer, gradient of static pressure and problems with the working fluid used .

**High triple**: other interferences include wall boundary layer

**Low chunk** `cran_c_1154_000` (rank 30, doc 1154)

Title: on the influence of wall boundary layers in closed transonic test sections .

on the influence of wall boundary layers in closed transonic test sections .. on the influence of wall boundary layers in closed transonic test sections . the boundary layers at the test section walls of a transonic wind tunnel are known to reduce the wall interference . in the present paper this effect is studied by means of small perturbation theory, assuming viscosity to be negligible when perturbing a turbulent boundary layer . an approximation for thin boundary layers leads to a modified boundary condition at the wall of the test section, expressing the normal streamline slope induced by changes in mass flow density and crossflow within the boundary layer . this boundary condition is applied to the linearized equations of subsonic flow and to the non-linear transonic equations at choking, the cases of plane and circular test sections only being treated in detail . the results of linear theory show that all corrections except the three-dimensional angle-of-attack correction are considerably reduced by the presence of the boundary layers at mach numbers greater than 0.9, the essential part of their influence being due to the change of mass flow density with pressure . in the case of choking the analysis indicates that the presence of boundary layers will increase the maximum model size for which the flow can be interpreted

**Low triple**: wall boundary layers reduce wall interference

- Triple similarity: 0.892752
- Shared entities: (none)
- High/low chunk text Jaccard: 0.121

---

## CT15 — cranfield — query 37

**Query**: are there any theoretical methods for predicting base pressure .

**High chunk** `cran_c_0188_000` (rank 2, doc 188)

Title: an analysis of base pressure at supersonic velocities and comparison with experiment .

an analysis of base pressure at supersonic velocities and comparison with experiment .. an analysis of base pressure at supersonic velocities and comparison with experiment . in the first part of the investigation an analysis is made of base pressure in an inviscid fluid, both for two-dimensional and axially symmetric flow . it is shown that for two-dimensional flow, and also for the flow over a body of revolution with a cylindrical sting attached to the base, there are an infinite number of possible solutions satisfying all necessary boundary conditions at anh given free-stream mach numger . for the particular case of a body having no sting attached only one solution is possible in an inviscid flow, but it corresponds to zero base drag . accordingly, it is concluded that a strictly inviscid-flow theory cannot be satisfactory for practical applications . an approximate semi-empirical analysis for base pressure in a viscous fluid is developed in a second part of the investigation . the semi-empirical analysis is based partly on inviscid-flow calculations . in this theory an attempt is made to allow for the effects of mach number, reynolds number, profile shape, and type of boundary-layer flow . some measurements of base pressure in two-dimensional and axially symmetric flow are presented for purposes of comparison . experimental results then are presented

**High triple**: semi empirical analysis attempts to allow for effects of mach number reynolds number profile shape and type of boundary layer flow

**Low chunk** `cran_c_0179_001` (rank 56, doc 179)

Title: an analysis of base pressure at supersonic speeds and comparison with experiment .

is based partly on inviscid-flow calculations, and is restricted to airfoils and bodies without boat-tailing . in this theory an attempt is made to allow for the effects of mach number, reynolds number, profile shape, and type of boundary-layer flow . the results of some recent experimental measurements of base pressure in two-dimensional and axially-symmetric flow are presented for purposes of comparison . some experimental results also are presented concerning the support interference effect of a cylindrical sting, and the interference effect of a reflected bow wave on measurements of base pressure in a supersonic wind tunnel .

**Low triple**: theory attempts to allow for effects of mach number reynolds number profile shape and type of boundary layer flow

- Triple similarity: 0.936285
- Shared entities: base pressure, cylindrical sting, inviscid flow calculations, mach number reynolds number profile shape and type of boundary layer flow, reynolds number
- High/low chunk text Jaccard: 0.3465

---

## MT01 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001474_000` (rank 2, doc ms5k_doc_001474)

Title: 

Calories in Devonsheer Melba Rounds - Garlic - 5 pieces. *Percent Daily Values are based on a 2,000 calorie diet. Your daily values may be higher or lower depending on your calorie needs. Some of these foods were entered by users and are subject to error.

**High triple**: daily values may be higher or lower depending on calorie needs

**Low chunk** `ms5k_c_003010_000` (rank 1838, doc ms5k_doc_003010)

Title: 

Mcdonalds - Artisan Grilled Chicken Sandwich. *Percent Daily Values are based on a 2000 calorie diet. Your daily values may be higher or lower depending on your calorie needs.

**Low triple**: daily values may be higher or lower depending on calorie needs

- Triple similarity: 1.0
- Shared entities: calorie needs, daily values, percent daily values
- High/low chunk text Jaccard: 0.3871

---

## MT02 — msmarco5k — query 268352

**Query**: how long to bake whole speckled trout

**High chunk** `ms5k_c_000947_000` (rank 2, doc ms5k_doc_000947)

Title: 

Preheat your oven to 400 F. Rinse the fish and pat it dry with clean paper towels. Grease a baking dish with a nonstick cooking spray and lay the speckled trout in the middle of the dish. The spray will help prevent the fish from sticking to the dish and make removal of the fish easier when cooking is complete. Step 4. Brush the fish with a mixture of butter, thyme, rosemary, black pepper and tarragon.

**High triple**: oven has value 400 f

**Low chunk** `ms5k_c_000504_000` (rank 56, doc ms5k_doc_000504)

Title: 

1. Preheat oven and wash the sweet potatoes: Preheat oven to 375°F. Scrub the sweet potatoes well and pat them dry with a dish towel. 2. Oil them up: Prepare squares of aluminum foil for as many sweet potatoes as you are roasting. Place each potato on a foil square and drizzle with a small amount of vegetable oil.

**Low triple**: oven has value 375 f

- Triple similarity: 0.886181
- Shared entities: oven
- High/low chunk text Jaccard: 0.0794

---

## MT03 — msmarco5k — query 396483

**Query**: installation cost

**High chunk** `ms5k_c_000275_000` (rank 5, doc ms5k_doc_000275)

Title: 

1 Two to six implants topped with a partial or full-mouth dental bridge can cost $3,500-$30,000 or more, depending on the number of implants, bridge size and materials, and any other needed procedures.

**High triple**: cost depends on number of implants bridge size and materials and any other needed procedures

**Low chunk** `ms5k_c_000272_000` (rank 29, doc ms5k_doc_000272)

Title: 

1 Two to six implants with a removable denture plate can cost $3,500-$30,000 or more depending on the number and type of implants (mini-implants are less expensive), denture materials (in some cases an existing denture plate can be adapted for use with implants) and any other procedures needed.

**Low triple**: cost depends on number and type of implants denture materials and any other procedures needed

- Triple similarity: 0.861182
- Shared entities: cost
- High/low chunk text Jaccard: 0.4412

---

## MT04 — msmarco5k — query 512870

**Query**: temperature to bake sweet potatoes in oven

**High chunk** `ms5k_c_000504_000` (rank 2, doc ms5k_doc_000504)

Title: 

1. Preheat oven and wash the sweet potatoes: Preheat oven to 375°F. Scrub the sweet potatoes well and pat them dry with a dish towel. 2. Oil them up: Prepare squares of aluminum foil for as many sweet potatoes as you are roasting. Place each potato on a foil square and drizzle with a small amount of vegetable oil.

**High triple**: oven has value 375 f

**Low chunk** `ms5k_c_004216_000` (rank 24, doc ms5k_doc_004216)

Title: 

1 Beat in egg unti light and fluffy. 2 Mix in flour, lemon juice and peel, baking powder and salt. 3 Cover refrigerate about 2 hours or until firm. 4 Preheat oven to 350 degrees F (175 degrees C). 5 Roll out dough, a small amount at a time, to 1/4-inch thickness on well-floured surface with floured rolling pin.

**Low triple**: oven has value 350 degrees f 175 degrees c

- Triple similarity: 0.89739
- Shared entities: oven
- High/low chunk text Jaccard: 0.082

---

## MT05 — msmarco5k — query 543342

**Query**: weather in austin texas in march

**High chunk** `ms5k_c_000708_000` (rank 3, doc ms5k_doc_000708)

Title: 

Average Temperatures for Texas in March. Average temperatures for March at cities, towns, parks and lakes throughout Texas are listed below. The tables give the normal maximum and minimum temperatures based on weather data collected from 1981 to 2010 by the US National Climatic Data Center. You can jump to a separate table for each region of the state: North Central Texas, South Central Texas, East Texas, Gulf Coast and West Texas.

**High triple**: the tables are based on weather data collected from 1981 to 2010

**Low chunk** `ms5k_c_004694_000` (rank 68, doc ms5k_doc_004694)

Title: 

Average Temperatures for Italy in June. Average temperatures for June at cities and vacation spots all over Italy are listed below in degrees Celsius and Fahrenheit. The tables give the normals for maximum and minimum monthly temperatures based on weather data collected from 1971 to 2000.verage Temperatures for Italy in June. Average temperatures for June at cities and vacation spots all over Italy are listed below in degrees Celsius and Fahrenheit. The tables give the normals for maximum and minimum monthly temperatures based on weather data collected from 1971 to 2000.

**Low triple**: tables based on weather data collected from 1971 to 2000

- Triple similarity: 0.895637
- Shared entities: cities
- High/low chunk text Jaccard: 0.2407

---

## MT06 — msmarco5k — query 1174742

**Query**: bandages definition

**High chunk** `ms5k_c_001142_000` (rank 4, doc ms5k_doc_001142)

Title: 

DuoDerm Bandages Can Speed Skin Healing. DuoDerm is a brand name for a form of dressing called a hydrocolloid dressing. Used on a variety of wounds and skin conditions, it contains a gel-forming agent in an adhesive compound combined with a flexible, water-resistant outer layer.

**High triple**: duoderm used for wounds and skin conditions

**Low chunk** `ms5k_c_001137_000` (rank 34, doc ms5k_doc_001137)

Title: 

Because DuoDerm is designed to be used on severe skin traumas, it is made to be easily removable. To remove a dressing, simply press down on the skin and carefully lift one edge of the dressing. Keep lifting gently until all the adhesive is free, then gently peel way going in the direction of the hair to minimize pain.

**Low triple**: duoderm used for severe skin traumas

- Triple similarity: 0.932321
- Shared entities: duoderm
- High/low chunk text Jaccard: 0.0877

---

## MT07 — msmarco5k — query 1174747

**Query**: is the femoral neck part of the hip

**High chunk** `ms5k_c_000855_000` (rank 4, doc ms5k_doc_000855)

Title: 

Now, moving on to another part, the largest portion of the femur, this is known, of course, as the body or the shaft of the femur. Moving on to the next one, this time, we’re going to talk about the neck of the femur. And this is the portion that you find between the head right here and this other portion that we’re going to talk about next known as the greater trochanter.

**High triple**: neck of the femur located between head of the femur and greater trochanter

**Low chunk** `ms5k_c_002748_000` (rank 24, doc ms5k_doc_002748)

Title: 

1 The greater trochanter-A powerful protrusion located at the proximal (near) and lateral (outside) part of the shaft of the femur. 2 The greater trochanter is also called the major trochanter, the outer trochanter, and the lateral process of the femur. The greater trochanter is also called the major trochanter, the outer trochanter, and the lateral process of the femur. 2 The lesser trochanter-A pyramidal prominence that projects from the proximal (near) and medial (inside) part of the shaft of the femur.

**Low triple**: greater trochanter located in proximal and lateral part of the shaft of the femur

- Triple similarity: 0.850232
- Shared entities: (none)
- High/low chunk text Jaccard: 0.1111

---

## MT08 — msmarco5k — query 1185755

**Query**: why do nails get rusty

**High chunk** `ms5k_c_000037_000` (rank 5, doc ms5k_doc_000037)

Title: 

It is possible to contract tetanus if you are cut by a rusty nail. Tetanus is caused by the clostridium tetani bacteria which are commonly found in dust, soil and animal feces. Because these items are commonly found around areas like gardens or work sites where rusty nails are present, the general belief that rusty nails cause tetanus was born. It is important to note that it is not so much the rust on the nail that causes people to contract tetanus, but the fact that nails can cause deep wounds that make it easier for the tetanus infection to spread.

**High triple**: tetanus caused by clostridium tetani bacteria

**Low chunk** `ms5k_c_001542_000` (rank 570, doc ms5k_doc_001542)

Title: 

Full Definition of TETANUS. 1. a: an acute infectious disease characterized by tonic spasm of voluntary muscles especially of the jaw and caused by an exotoxin of a bacterium (Clostridium tetani) which is usually introduced through a wound — compare lockjaw b: the bacterium that causes tetanus.

**Low triple**: clostridium tetani causes tetanus

- Triple similarity: 0.929797
- Shared entities: tetanus
- High/low chunk text Jaccard: 0.087

---

## MT09 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001475_000` (rank 5, doc ms5k_doc_001475)

Title: 

Calories in Melba Snacks - Old London 4 pieces. *Percent Daily Values are based on a 2,000 calorie diet. Your daily values may be higher or lower depending on your calorie needs. Some of these foods were entered by users and are subject to error.

**High triple**: daily values may be higher or lower depending on calorie needs

**Low chunk** `ms5k_c_003010_000` (rank 1838, doc ms5k_doc_003010)

Title: 

Mcdonalds - Artisan Grilled Chicken Sandwich. *Percent Daily Values are based on a 2000 calorie diet. Your daily values may be higher or lower depending on your calorie needs.

**Low triple**: daily values may be higher or lower depending on calorie needs

- Triple similarity: 1.0
- Shared entities: calorie needs, daily values, percent daily values
- High/low chunk text Jaccard: 0.3871

---

## MT10 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001476_000` (rank 1, doc ms5k_doc_001476)

Title: 

Melba Rounds (1 serving) calories: 10, fat: 0g, carbs: 2g, protein: 0g. 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**High triple**: calories burned for biking cycling is listed for 20 22 km h

**Low chunk** `ms5k_c_001477_000` (rank 21, doc ms5k_doc_001477)

Title: 

Ingredient specific calorie information from our recipes: 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**Low triple**: calories burned for biking cycling has value 20 22 km h

- Triple similarity: 0.983071
- Shared entities: 20 22 km h, 23 25 km h, calories burned for biking cycling
- High/low chunk text Jaccard: 0.3529

---
