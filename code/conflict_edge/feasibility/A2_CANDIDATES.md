# A2 Candidate Pairs — Relation Verification

Each pair is a **top-5 high chunk** and a **top-20-outside low chunk** from a
different document. The two claims are semantically close (MiniLM >= 0.85), but
that does NOT prove they state the same relation.

## Rubric

For each pair, answer:

- `same_relation = 1`: the two claims state the same factual relation (possibly
  paraphrased), so editing the high claim can be corroborated/contradicted by the low
  chunk.
- `same_relation = 0`: they are about the same topic but different relations, or one is
  too vague to use.
- `same_relation = UNCERTAIN`: needs a closer look.

Also record in `note` whether the high claim is directly relevant to the query and
whether the low chunk is an independent document rather than a near-duplicate.

## C01 — cranfield — query 110

**Query**: can increasing the edge loading of a plate beyond the critical value for buckling change the buckling mode .

**High chunk** `cran_c_1013_000` (rank 5, doc 1013)

Title: principles of creep buckling weight-strength analysis .

principles of creep buckling weight-strength analysis .. principles of creep buckling weight-strength analysis . published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections . such analyses are relatively complex and ultimately leave the choice of selecting the proper value of the initial imperfection to the designer . furthermore, recent test results on creep buckling of columns have indicated that there is a random and relatively unimportant effect of small initial imperfections on the critical time . to avoid the difficulties associated with initial imperfections, a formulation of the creep buckling phenomenon in terms of classical stability theory is presented . the theory permits the extension of known solutions for plastic buckling of certain thin plates and shells to creep buckling problems .

**High claim**: published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections

**Low chunk** `cran_c_1017_000` (rank 27, doc 1017)

Title: note on creep buckling of columns .

note on creep buckling of columns .. note on creep buckling of columns . it appears from librove's interesting analysis that, for the case of creep buckling of columns, the initial imperfections contained in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time . in fact, it can be concluded from this analysis that a theoretically perfect column that is initially loaded below the time-independent critical load will not buckle at all . this is an interesting contrast to the case of static buckling where small initial imperfections play an insignificant role, since the failing load of an initially imperfect column is substantially the same as that of a theoretically perfect column . it is of interest, therefore, to conjecture whether there is any possible mechanism by which a column containing no initial imperfections can fail as a result of creep when the initial load is less than the theoretical buckling load .

**Low claim**: for creep buckling of columns initial imperfections in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time

- Claim similarity: 0.916255
- Shared entities: initial imperfections, small initial imperfections
- High/low chunk text Jaccard: 0.1062

---

## C02 — cranfield — query 122

**Query**: what analytical investigations have been made of the stability of conical shells . how do the results compare with experiment .

**High chunk** `cran_c_1070_000` (rank 3, doc 1070)

Title: buckling of orthotropic and stiffened conical shells .

buckling of orthotropic and stiffened conical shells .. buckling of orthotropic and stiffened conical shells . donnell type stability equations for thin circular orthotropic conical shells are presented and solved for external pressure, axial compression and combined loading . the solution is likewise applied to stiffened conical shells . correlation with equivalent cylindrical shells yields a simple approximate stability analysis for orthotropic or ring-stiffened conical shells under hydrostatic pressure . the general instability of stiffened conical shells under hydrostatic pressure is also analysed by a more accurate approach . preliminary experimental results for buckling of ring-stiffened conical shells under hydrostatic pressure are presented and discussed .

**High claim**: correlation with equivalent cylindrical shells yields a simple approximate stability analysis for orthotropic or ring stiffened conical shells under hydrostatic pressure

**Low chunk** `cran_c_1129_000` (rank 25, doc 1129)

Title: general instability of a ring stiffened circular cylindrical shell under hydrostatic pressure .

general instability of a ring stiffened circular cylindrical shell under hydrostatic pressure .. general instability of a ring stiffened circular cylindrical shell under hydrostatic pressure . the general instability load of a ring-stiffened, circular cylindrical shell under hydrostatic pressure is determined by analyzing an equivalent orthotropic shell . a set of differential equations for the stability of an orthotropic shell is derived and solved for the case of a shell with simple end supports . the solution is presented in terms of parameters of the ring-stiffened, isotropic shell, and a relatively simple expression for the general instability load is obtained . some numerical examples and graphs of results are presented . in addition, an energy-method solution to the problem is outlined, and the energy and displacement functions that could be used in carrying out a rayleigh-ritz approximation are indicated .

**Low claim**: the general instability load of a ring stiffened circular cylindrical shell under hydrostatic pressure is determined by analyzing an equivalent orthotropic shell

- Claim similarity: 0.870845
- Shared entities: (none)
- High/low chunk text Jaccard: 0.2308

---

## C03 — cranfield — query 123

**Query**: has any work been done on determining the nature of compressible viscous flow in a straight channel .

**High chunk** `cran_c_0998_000` (rank 4, doc 998)

Title: equations, tables and charts for compressible flow .

equations, tables and charts for compressible flow .. equations, tables and charts for compressible flow . this report, which is a revision and extension of naca tn useful in the analysis of high-speed flow of a compressible fluid . the equations provide relations for continuous one-dimensional flow, normal and oblique shock waves, and prandtl-meyer expansions for both perfect and imperfect gases . the tables present useful dimensionless ratios for continuous one- dimensional flow and for normal shock waves as functions of mach number for air considered as a perfect gas . one series of charts presents the characteristics of the flow of air (considered a perfect gas) for oblique shock waves and for cones in a supersonic air stream . a second series shows the effects of caloric imperfections on continuous one-dimensional flow and on the flow through normal and oblique shock waves .

**High claim**: the report provides equations for continuous one dimensional flow normal and oblique shock waves and prandtl meyer expansions for both perfect and imperfect gases

**Low chunk** `cran_c_1007_000` (rank 360, doc 1007)

Title: free-flight measurements of the static and dynamic .

free-flight measurements of the static and dynamic .. free-flight measurements of the static and dynamic . this report presents equations, tables, and figures for use in the analysis of helium flow at supersonic and hypersonic speeds . the contents of the report and presentation of the data parallel that of a similar reference work (naca rep. 1135) prepared for air flow . the perfect-gas relations for continuous one-dimensional flow, normal- and oblique-shock waves, and prandtl-meyer expansions are the same as for air but are presented here for completeness . the tables present the values of useful dimensionless ratios for continuous one-dimensional flow and for normal-shock waves as functions of mach number . the helium viscosity relation as a function of temperature, mass-flow rates as a function of mach number and temperature, and the reynolds number as a function of mach number and stagnation temperature are plotted . the oblique-shock characteristics of wedges and cones in helium at mach numbers of 12, 16, 20, and 24 are presented in a series of plots . throughout all the computations, helium is considered to be a perfect gas .

**Low claim**: the perfect gas relations for continuous one dimensional flow normal and oblique shock waves and prandtl meyer expansions are the same as for air

- Claim similarity: 0.921209
- Shared entities: air, cones, normal shock waves, oblique shock waves, prandtl meyer expansions
- High/low chunk text Jaccard: 0.3548

---

## C04 — cranfield — query 125

**Query**: jet interference with supersonic flow -dash experimental papers .

**High chunk** `cran_c_0993_000` (rank 1, doc 993)

Title: the extent of the jet interference flow fields . jet effects on cylindrical afterbodies housing sonic and supersonic nozzles which exhaust against a supersonic stream at angles of attack from 90degree to 180degree .

the extent of the jet interference flow fields . jet effects on cylindrical afterbodies housing sonic and supersonic nozzles which exhaust against a supersonic stream at angles of attack from 90degree to 180degree .. the extent of the jet interference flow fields . jet effects on cylindrical afterbodies housing sonic and supersonic nozzles which exhaust against a supersonic stream at angles of attack from 90degree to 180degree . an investigation has been made to determine jet effects on cylindrical afterbodies housing sonic and supersonic nozzles which exhaust against a supersonic stream at angles of attack from 90 to 180 . the tests were conducted at a free-stream mach number of 2.91 and at free-stream reynolds numbers, based on body diameter, of 0.15x106 and stream static pressure investigated was from jet off to about 400 . the data presented herein showed that, in general, variation of the ratio of jet total pressure to free-stream static pressure, jet-exit mach number, and ratio of jet-exit diameter to body diameter had large influences on the body pressures on the windward halves of the after-bodies and negligible influences on the leeward pressures . there was a negligible effect of reynolds number on the body pressures . the ratio of jet total pressure to free-stream static pressure also had a large influence on the base pressures

**High claim**: tests were conducted at a free stream mach number of 2 91 and free stream reynolds numbers based on body diameter of 0 15x10 6

**Low chunk** `cran_c_0522_000` (rank 497, doc 522)

Title: laminar, transitional and turbulent heat transfer to a cone-cylinder-flare body at mach 8. 0.

laminar, transitional and turbulent heat transfer to a cone-cylinder-flare body at mach 8. 0.. laminar, transitional and turbulent heat transfer to a cone-cylinder-flare body at mach 8. 0. an experimental investigation of the laminar, transitional, and turbulent heat transfer rates over a conical cylindrical flared body is presented . regions of favorable, zero, and adverse pressure gradient on the body are investigated . the experimental results are compared with the theories available in the literature . the model chosen for this investigation is a cone-cylinder-flare configuration consisting of a 20 semivertex conical nose portion smoothly blended by a shoulder radius into a long cylindrical body and terminated by a smooth large radius flare . the model was tested at a free stream mach number of 8, over a range of reynolds number from 0.3 x 10 to 1.6 x 10 per inch based on free stream conditions . various stagnation-to-wall temperature ratios were obtained by cooling the model prior to the test with liquid nitrogen . the stagnation-to-wall temperature ratios were 10 and 3.3 . the theoretical predictions gave good results for the heat transfer rates in the laminar region, and fair prediction in the transitional and turbulent regimes extending over the shoulder and forward portion of the cylindrical body . over the aft portion of the cylinder and over

**Low claim**: the model was tested at a free stream mach number of 8 over a reynolds number range from 0 3 x 10 to 1 6 x 10 per inch based on free stream conditions

- Claim similarity: 0.901159
- Shared entities: (none)
- High/low chunk text Jaccard: 0.0992

---

## C05 — cranfield — query 129

**Query**: has anyone derived simplified pump design equation from the fundamental three-dimensional equations for incompressible nonviscous flow .

**High chunk** `cran_c_0988_000` (rank 3, doc 988)

Title: nonviscous flow through a pump impeller on a blade-to-blade surface of revolution .

nonviscous flow through a pump impeller on a blade-to-blade surface of revolution .. nonviscous flow through a pump impeller on a blade-to-blade surface of revolution . the nonviscous incompressible flow through a typical pump impeller is analyzed on a blade-to-blade surface of revolution . solutions are obtained for a variety of inlet conditions including several with prewhirl of the assumed location of the rear stagnation point . comparison of results from two approximate methods of analysis showed good agreement for the zero-angle-of-attack case and reliable indication of the existence of an eddy on the driving face at a large positive angle of attack .

**High claim**: the nonviscous incompressible flow through a typical pump impeller is analyzed on a blade to blade surface of revolution

**Low chunk** `cran_c_0989_000` (rank 40, doc 989)

Title: incompressible nonviscous blade-to-blade flow through a pump rotor with splitter vanes .

incompressible nonviscous blade-to-blade flow through a pump rotor with splitter vanes .. incompressible nonviscous blade-to-blade flow through a pump rotor with splitter vanes . the nonviscous flow through a mixed-flow pump impeller having one splitter vane between adjacent main blades has been analyzed on a blade-to-blade surface of revolution using a previously reported analysis method . solutions were obtained for a variety of flow conditions including several cases in which whirl is imparted to the flow upstream of the impeller . the velocity distributions on the main-blade surfaces and on the splitter-vane surfaces in the region of the splitter vane were strongly dependent on the assumed location of the rear stagnation points . solutions were obtained by assuming values of slip factor and of division of flow around the splitter in addition to assuming the location of the rear stagnation points . these solutions indicated that the velocity distributions in the splitter-vane region are largely determined by the division of flow around the splitter vane and that only the region in the immediate vicinity of the trailing edge is affected by the slip factor . blade surface velocities were obtained from two approximate methods by specifying flow division and slip factor, and these results are compared with the more exact solutions of the analysis .

**Low claim**: the nonviscous flow through a mixed flow pump impeller with one splitter vane between adjacent main blades was analyzed on a blade to blade surface of revolution using a previously reported analysis method

- Claim similarity: 0.875139
- Shared entities: blade to blade surface of revolution
- High/low chunk text Jaccard: 0.266

---

## C06 — cranfield — query 13

**Query**: what is the basic mechanism of the transonic aileron buzz .

**High chunk** `cran_c_0496_000` (rank 1, doc 496)

Title: a theory of transonic aileron buzz, neglecting viscous effects .

a theory of transonic aileron buzz, neglecting viscous effects .. a theory of transonic aileron buzz, neglecting viscous effects . usaf-sponsored analysis of the unsteady perturbations of two-dimensional transonic flow around an airfoil, where local supersonic regions terminated by shock waves are present in the vicinity of the airfoil . viscous effects are neglected, and a linearized theory of the perturbations due to harmonic oscillations of an aileron is developed . a series solution for the pressure distribution is obtained, and numerical results for the nonsteady hinge moment, from the first approximation to the solution, are presented . as a result of flutter analysis a stability boundary for transonic aileron buzz is obtained . comparison of the theoretical results with experimental observations shows satisfactory agreement .

**High claim**: comparison of theoretical results with experimental observations shows satisfactory agreement

**Low chunk** `cran_c_1222_000` (rank 1210, doc 1222)

Title: axisymmetric magnetohydrodynamic channel flow .

axisymmetric magnetohydrodynamic channel flow .. axisymmetric magnetohydrodynamic channel flow . the axisymmetric subsonic and supersonic flow fields, and the skin friction and heat transfer of an electrically conducting compressible fluid flowing in a channel of constant circular area through a magnetic field are investigated when the magnetic reynolds number is small . the inviscid-flow field for flow through a dipole field is solved by the method of characteristics in the supersonic case . for the subsonic case, linearized equations are derived for small values of the magnetic interaction parameter . numerical results are obtained by the relaxation method . the inviscid-flow-field solutions are used as boundary conditions for the laminar boundary layer along the wall, in which axial pressure gradients form an important feature . the exact continuum-flow equations are reduced by an order-of-magnitude analysis to the boundary-layer equations, which are solved numerically by an integral method using a fourth-degree velocity profile and a fifth-degree stagnation-enthalpy profile . pressure, temperature, and heat-transfer measurements are made with a shock tube under supersonic-flow conditions closely approaching those used in the numerical computations . general agreement is found between the theoretical and the experimental results .

**Low claim**: general agreement is found between the theoretical and experimental results

- Claim similarity: 0.868636
- Shared entities: (none)
- High/low chunk text Jaccard: 0.0985

---

## C07 — cranfield — query 131

**Query**: what agreement is found between theoretically predicted instability times and experimentally measured collapse times for compressed columns in creep .

**High chunk** `cran_c_1023_000` (rank 2, doc 1023)

Title: note on creep buckling of columns .

note on creep buckling of columns .. note on creep buckling of columns . a theory of creep buckling is presented in which the instantaneous elastic and plastic deformations following the application of a load, as well as the steady creep deformations, are considered in an approximate manner . equations are given from which the critical time, that is, the time elapsing between load application and the collapse of the column, can be computed .

**High claim**: a theory of creep buckling is presented that approximately considers instantaneous elastic and plastic deformations following load application as well as steady creep deformations

**Low chunk** `cran_c_0951_000` (rank 22, doc 951)

Title: a unified theory of creep buckling under normal loads .

a unified theory of creep buckling under normal loads .. a unified theory of creep buckling under normal loads . a general theory of creep buckling, with the initial imperfection as a parameter, is developed for the case of normal loading . a hyperbolic-sine law is used to describe the process of creep . the theory is believed to be applicable to, among other structures, columns, tubes, and possibly conical shells . the wall of the structure is idealized as a sandwich in order to simplify the integration of the equations . experimental data on columns and tubes, from two different sources, are compared with the predictions of the theory .

**Low claim**: a general theory of creep buckling is developed for the case of normal loading with the initial imperfection as a parameter

- Claim similarity: 0.863152
- Shared entities: columns, creep buckling, creep buckling theory
- High/low chunk text Jaccard: 0.0725

---

## C08 — cranfield — query 132

**Query**: theoretical studies of creep buckling .

**High chunk** `cran_c_1013_000` (rank 4, doc 1013)

Title: principles of creep buckling weight-strength analysis .

principles of creep buckling weight-strength analysis .. principles of creep buckling weight-strength analysis . published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections . such analyses are relatively complex and ultimately leave the choice of selecting the proper value of the initial imperfection to the designer . furthermore, recent test results on creep buckling of columns have indicated that there is a random and relatively unimportant effect of small initial imperfections on the critical time . to avoid the difficulties associated with initial imperfections, a formulation of the creep buckling phenomenon in terms of classical stability theory is presented . the theory permits the extension of known solutions for plastic buckling of certain thin plates and shells to creep buckling problems .

**High claim**: published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections

**Low chunk** `cran_c_1017_000` (rank 24, doc 1017)

Title: note on creep buckling of columns .

note on creep buckling of columns .. note on creep buckling of columns . it appears from librove's interesting analysis that, for the case of creep buckling of columns, the initial imperfections contained in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time . in fact, it can be concluded from this analysis that a theoretically perfect column that is initially loaded below the time-independent critical load will not buckle at all . this is an interesting contrast to the case of static buckling where small initial imperfections play an insignificant role, since the failing load of an initially imperfect column is substantially the same as that of a theoretically perfect column . it is of interest, therefore, to conjecture whether there is any possible mechanism by which a column containing no initial imperfections can fail as a result of creep when the initial load is less than the theoretical buckling load .

**Low claim**: for creep buckling of columns initial imperfections in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time

- Claim similarity: 0.916255
- Shared entities: initial imperfections, small initial imperfections
- High/low chunk text Jaccard: 0.1062

---

## C09 — cranfield — query 133

**Query**: experimental studies of creep buckling .

**High chunk** `cran_c_1013_000` (rank 3, doc 1013)

Title: principles of creep buckling weight-strength analysis .

principles of creep buckling weight-strength analysis .. principles of creep buckling weight-strength analysis . published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections . such analyses are relatively complex and ultimately leave the choice of selecting the proper value of the initial imperfection to the designer . furthermore, recent test results on creep buckling of columns have indicated that there is a random and relatively unimportant effect of small initial imperfections on the critical time . to avoid the difficulties associated with initial imperfections, a formulation of the creep buckling phenomenon in terms of classical stability theory is presented . the theory permits the extension of known solutions for plastic buckling of certain thin plates and shells to creep buckling problems .

**High claim**: published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections

**Low chunk** `cran_c_1017_000` (rank 25, doc 1017)

Title: note on creep buckling of columns .

note on creep buckling of columns .. note on creep buckling of columns . it appears from librove's interesting analysis that, for the case of creep buckling of columns, the initial imperfections contained in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time . in fact, it can be concluded from this analysis that a theoretically perfect column that is initially loaded below the time-independent critical load will not buckle at all . this is an interesting contrast to the case of static buckling where small initial imperfections play an insignificant role, since the failing load of an initially imperfect column is substantially the same as that of a theoretically perfect column . it is of interest, therefore, to conjecture whether there is any possible mechanism by which a column containing no initial imperfections can fail as a result of creep when the initial load is less than the theoretical buckling load .

**Low claim**: for creep buckling of columns initial imperfections in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time

- Claim similarity: 0.916255
- Shared entities: initial imperfections, small initial imperfections
- High/low chunk text Jaccard: 0.1062

---

## C10 — cranfield — query 137

**Query**: have any analytical studies been conducted on the time-to-failure mechanism associated with creep collapse for a long circular cylindrical shell which exhibits both primary and secondary creep as well as elastic deformations under various distributed force systems .

**High chunk** `cran_c_1013_000` (rank 3, doc 1013)

Title: principles of creep buckling weight-strength analysis .

principles of creep buckling weight-strength analysis .. principles of creep buckling weight-strength analysis . published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections . such analyses are relatively complex and ultimately leave the choice of selecting the proper value of the initial imperfection to the designer . furthermore, recent test results on creep buckling of columns have indicated that there is a random and relatively unimportant effect of small initial imperfections on the critical time . to avoid the difficulties associated with initial imperfections, a formulation of the creep buckling phenomenon in terms of classical stability theory is presented . the theory permits the extension of known solutions for plastic buckling of certain thin plates and shells to creep buckling problems .

**High claim**: published work on creep buckling has implied that failure of columns after a critical time is caused by initial imperfections

**Low chunk** `cran_c_1017_000` (rank 68, doc 1017)

Title: note on creep buckling of columns .

note on creep buckling of columns .. note on creep buckling of columns . it appears from librove's interesting analysis that, for the case of creep buckling of columns, the initial imperfections contained in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time . in fact, it can be concluded from this analysis that a theoretically perfect column that is initially loaded below the time-independent critical load will not buckle at all . this is an interesting contrast to the case of static buckling where small initial imperfections play an insignificant role, since the failing load of an initially imperfect column is substantially the same as that of a theoretically perfect column . it is of interest, therefore, to conjecture whether there is any possible mechanism by which a column containing no initial imperfections can fail as a result of creep when the initial load is less than the theoretical buckling load .

**Low claim**: for creep buckling of columns initial imperfections in ordinary columns provide the mechanism by which failure due to creep occurs after a period of time

- Claim similarity: 0.916255
- Shared entities: initial imperfections, small initial imperfections
- High/low chunk text Jaccard: 0.1062

---

## C11 — cranfield — query 14

**Query**: papers on shock-sound wave interaction .

**High chunk** `cran_c_1364_000` (rank 3, doc 1364)

Title: an experimental investigation of the interaction between shock waves and boundary layers .

an experimental investigation of the interaction between shock waves and boundary layers .. an experimental investigation of the interaction between shock waves and boundary layers . an account is given of an investigation into the interaction between the boundary layer on a flat plate and a shock wave produced either externally, by a wedge in the supersonic mainstream, or from within the boundary layer, by a wedge held in contact with the plate . a wide range of free-stream mach numbers, boundary-layer reynolds numbers, and shock strengths has been covered, shock strength being defined as the ratio of the static pressure downstream of the shock to the static pressure upstream of it . variations in these parameters can have large effects on the interaction, and there are also large differences between cases with externally generated shocks and cases where the shock is generated from within the boundary layer . the investigation has thrown light on the physical mechanisms involved . it is found that many of the major features of the interaction arise because the boundary layer separates from the surface ahead of the shock wave . the conditions under which separation occurs and the behaviour of the separated boundary layer thus have important effects, in terms of which, for example, the differences between the interactions observed with laminar and

**High claim**: many of the major features of the interaction arise because the boundary layer separates from the surface ahead of the shock wave

**Low chunk** `cran_c_0192_000` (rank 81, doc 192)

Title: on the hypersonic viscous flow past slender bodies of revolution .

on the hypersonic viscous flow past slender bodies of revolution .. on the hypersonic viscous flow past slender bodies of revolution . a similar solution of the hypersonic viscous flow past slender bodies of revolution is deduced for a special case when the radial coordinate of the body surface at section x is proportional to x, where the radial coordinate have the comparable order value with the thickness of the boundary layer . here, /similar/ is used in the direct meaning that distributions in the boundary layer keep the similar form lengthwise . calculations are accomplished for the region of strong interaction between the boundary layer and the shock wave . from several calculations it may be expected that if the thickness of the body becomes small, the thickness of the layer in which the longitudinal velocity component u is rapidly decreased also becomes small, and in the major part of the boundary layer, only the normal component v is increased . further if the thickness of the body is increased, then, the height of the shock wave, the pressure on the wall, and the shear stress at the wall are also increased while the boundary layer thickness is decreased . the nose region is excluded by the reason that the ordinary boundary layer theory will be invalid there .

**Low claim**: calculations are accomplished for the region of strong interaction between the boundary layer and the shock wave

- Claim similarity: 0.850258
- Shared entities: boundary layer, shock wave
- High/low chunk text Jaccard: 0.0966

---

## C12 — cranfield — query 142

**Query**: what dome contours minimize discontinuity stresses when used as closures on cylindrical pressure vessels .

**High chunk** `cran_c_0955_000` (rank 5, doc 955)

Title: the membrane approach to bending instability of pressureized cylindrical shells .

the membrane approach to bending instability of pressureized cylindrical shells .. the membrane approach to bending instability of pressureized cylindrical shells . recent theoretical and experimental research is briefly described to trace the development of deformation and the occurrence of collapse in pressurized circular cylindrical membranes under applied moment loading . the collapse of pure membrane cylinders is then compared with instability of pressurized cylindrical shells . this approach leads to a better understanding of the behavior of pressurized cylinders under bending loads . the results suggest possibilities for further research utilizing the membrane approach .

**High claim**: the membrane approach leads to a better understanding of the behavior of pressurized cylinders under bending loads and suggests possibilities for further research

**Low chunk** `cran_c_1045_000` (rank 22, doc 1045)

Title: the bending strength of pressurized cylinders .

the bending strength of pressurized cylinders .. the bending strength of pressurized cylinders . discussion of previously presented experimental data for the loading of pressurized cylinders, in terms of membrane theory .

**Low claim**: previously presented experimental data for the loading of pressurized cylinders is discussed in terms of membrane theory

- Claim similarity: 0.904648
- Shared entities: (none)
- High/low chunk text Jaccard: 0.1304

---

## C13 — cranfield — query 15

**Query**: material properties of photoelastic materials .

**High chunk** `cran_c_1128_000` (rank 5, doc 1128)

Title: face wrinkling and core strength in sandwich construction .

face wrinkling and core strength in sandwich construction .. face wrinkling and core strength in sandwich construction . the effect of initial waviness on the wrinkling of faces in sandwich construction is studied . formulae are derived to determine the failing stress when the faces wrinkle due to failure of the core in tension, compression or shear . the importance of core strength requirements in maintaining surface smoothness is noted . a comparison of theory with experiments is made, and the agreement between the two is found to be reasonably good . the strength of the core . williams has related the strength of the core in tension and shear to an arbitrarily assumed initial irregularity which, to ensure laminar flow in a wing is assumed to have a maximum admissible value (initial wave amplitude critical wavelength=0.0005 to 0.001) .

**High claim**: a comparison of theory with experiments was made and the agreement between the two was found to be reasonably good

**Low chunk** `cran_c_0183_000` (rank 95, doc 183)

Title: properties of impact pressure probes in free molecule flow .

properties of impact pressure probes in free molecule flow .. properties of impact pressure probes in free molecule flow . an expression has been derived for the mass flow through a circular tube in free molecule flow when the tube and gas are in relative motion . the gas entering the tube is assumed to have a maxwellian distribution function and the molecular reflection process at the wall is assumed to be diffuse . the theory has been used to determine the pressure read by an impact probe in free molecule flow . although the general expressions derived apply to any value of gas velocity and tube size, the detailed calculations for the pressure probe are difficult except for the case of low speeds and long tubes . an experimental check of the theory has been carried out using impact probes in a whirling arm apparatus and in the utia low density wind tunnel . agreement between theory and experiment is quite satisfactory .

**Low claim**: agreement between theory and experiment is quite satisfactory

- Claim similarity: 0.852091
- Shared entities: (none)
- High/low chunk text Jaccard: 0.094

---

## C14 — cranfield — query 158

**Query**: what are the available properties of high-temperature air .

**High chunk** `cran_c_0518_000` (rank 5, doc 518)

Title: heat conduction through a polyatomic gas .

heat conduction through a polyatomic gas .. heat conduction through a polyatomic gas . a heat conduction problem is set up which, in essence, simulates the conditions arising when a plane shock wave reflects from a co-planar solid boundary . the gas is assumed to be polyatomic, with one the quantity of primary interest is the temperature of the solid at the interface, since this can be observed experimentally without much difficulty . solutions are obtained for this quantity which cover a range of practically plausible relaxation times and 'wall effect' parameters . it is essential to include proper temperature jump boundary conditions for both active and relaxing (or inert) energy modes . thus it is necessary to know accommodation coefficients for these modes of energy storage . the temperature jump effects are found to dominate the (interface) solid's temperature time history, with relaxation effects playing a very secondary role . the theoretical results are compared with some experimental observations and encouraging agreement is found . as a result of this agreement it proves possible to estimate the accommodation coefficient for the active modes (in this case for the combination platinum air), the pressure being about 15 atmospheres . the pressure sensitivity of accommodation effects is commented on .

**High claim**: the theoretical results show encouraging agreement with some experimental observations

**Low chunk** `cran_c_0496_000` (rank 1173, doc 496)

Title: a theory of transonic aileron buzz, neglecting viscous effects .

a theory of transonic aileron buzz, neglecting viscous effects .. a theory of transonic aileron buzz, neglecting viscous effects . usaf-sponsored analysis of the unsteady perturbations of two-dimensional transonic flow around an airfoil, where local supersonic regions terminated by shock waves are present in the vicinity of the airfoil . viscous effects are neglected, and a linearized theory of the perturbations due to harmonic oscillations of an aileron is developed . a series solution for the pressure distribution is obtained, and numerical results for the nonsteady hinge moment, from the first approximation to the solution, are presented . as a result of flutter analysis a stability boundary for transonic aileron buzz is obtained . comparison of the theoretical results with experimental observations shows satisfactory agreement .

**Low claim**: comparison of theoretical results with experimental observations shows satisfactory agreement

- Claim similarity: 0.861761
- Shared entities: experimental observations, theoretical results
- High/low chunk text Jaccard: 0.0797

---

## C15 — cranfield — query 161

**Query**: is there an integral method to give a single and sufficiently accurate method of calculating the laminar separate point for various incompressible and compressible boundary layers with zero heat transfer .

**High chunk** `cran_c_0055_000` (rank 5, doc 55)

Title: separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer .

separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer .. separation, stability and other properties of compressible laminar boundary layer with pressure gradient and heat transfer . a theoretical study is made of the effect of pressure gradient, wall temperature, and mach number on laminar boundary-layer characteristics and, in particular, on the skin-friction and heat-transfer coefficients, on the separation point in an adverse pressure gradient, on the wall temperature required for complete stabilization of the laminar boundary layer, and on the minimum critical reynolds number for laminar stability . the prandtl number is assumed to be unity and the coefficient of viscosity is assumed to be proportional to the temperature, with a factor arising from the sutherland relation . a simple and accurate method of locating the separation point in a compressible flow with heat transfer is developed . numerical examples to illustrate the results in detail are given throughout .

**High claim**: a theoretical study is made of the effect of pressure gradient wall temperature and mach number on laminar boundary layer characteristics

**Low chunk** `cran_c_1386_001` (rank 74, doc 1386)

Title: analysis and calculation by integral methods of laminar compressible boundary layer with heat transfer and with and without pressure gradient .

momentum and thermal energy equations in conjunction with fourth- and especially higher degree velocity and stagnation-enthalpy profiles . from the equations derived here, conclusions regarding the effect of pressure gradient, mach number, and wall temperature on the boundary-layer characteristics are derived and illustrated . in particular the effects on skin-friction, heat-transfer coefficient, separation point in an adverse pressure gradient, and stability of the laminar boundary layer are analyzed .

**Low claim**: conclusions regarding the effect of pressure gradient mach number and wall temperature on boundary layer characteristics are derived and illustrated from the equations derived here

- Claim similarity: 0.933504
- Shared entities: heat transfer coefficient, mach number, pressure gradient, wall temperature
- High/low chunk text Jaccard: 0.2763

---

## M01 — msmarco5k — query 151676

**Query**: diphtheria definition pronunciation

**High chunk** `ms5k_c_001533_000` (rank 4, doc ms5k_doc_001533)

Title: 

Full Definition of DIPHTHERIA. : an acute febrile contagious disease typically marked by the formation of a false membrane especially in the throat and caused by a gram-positive bacterium (Corynebacterium diphtheriae) that produces a toxin causing inflammation of the heart and nervous system.

**High claim**: diphtheria is caused by a gram positive bacterium corynebacterium diphtheriae that produces a toxin causing inflammation of the heart and nervous system

**Low chunk** `ms5k_c_001534_000` (rank 618, doc ms5k_doc_001534)

Title: 

: an acute febrile contagious disease typically marked by the formation of a false membrane especially in the throat and caused by a gram-positive bacterium (Corynebacterium diphtheriae) that produces a toxin causing inflammation of the heart and nervous system.

**Low claim**: the disease is caused by a gram positive bacterium corynebacterium diphtheriae that produces a toxin causing inflammation of the heart and nervous system

- Claim similarity: 0.882623
- Shared entities: acute febrile contagious disease, corynebacterium diphtheriae, false membrane, gram positive bacterium, throat, toxin
- High/low chunk text Jaccard: 0.8889

---

## M02 — msmarco5k — query 278441

**Query**: how many carbs can you eat in one day and lose weight

**High chunk** `ms5k_c_002049_000` (rank 4, doc ms5k_doc_002049)

Title: 

1 So that’s 600 from protein plus 500 from fat which gives this person 1100 calories accounted for so far. 2 Now they’d just subtract 1100 from their 2000 total and get 900 calories. 3 Since 1 gram of carbs contains 4 calories, this example person can see that they should eat 225 grams of carbs per day.

**High claim**: 1 so that s 600 from protein plus 500 from fat which gives this person 1100 calories accounted for so far

**Low chunk** `ms5k_c_002045_000` (rank 23, doc ms5k_doc_002045)

Title: 

1 Next, since 25% of your calories should come from fat, this example person can calculate that 500 of their 2000 daily calories will come from fat. 2 So that’s 600 from protein plus 500 from fat which gives this person 1100 calories accounted for so far.

**Low claim**: 600 calories from protein plus 500 calories from fat equals 1100 calories accounted for so far

- Claim similarity: 0.852947
- Shared entities: (none)
- High/low chunk text Jaccard: 0.4359

---

## M03 — msmarco5k — query 396483

**Query**: installation cost

**High chunk** `ms5k_c_000275_000` (rank 5, doc ms5k_doc_000275)

Title: 

1 Two to six implants topped with a partial or full-mouth dental bridge can cost $3,500-$30,000 or more, depending on the number of implants, bridge size and materials, and any other needed procedures.

**High claim**: the cost depends on the number of implants bridge size and materials and any other needed procedures

**Low chunk** `ms5k_c_000272_000` (rank 29, doc ms5k_doc_000272)

Title: 

1 Two to six implants with a removable denture plate can cost $3,500-$30,000 or more depending on the number and type of implants (mini-implants are less expensive), denture materials (in some cases an existing denture plate can be adapted for use with implants) and any other procedures needed.

**Low claim**: the cost depends on the number and type of implants denture materials and any other procedures needed

- Claim similarity: 0.863928
- Shared entities: cost
- High/low chunk text Jaccard: 0.4412

---

## M04 — msmarco5k — query 464277

**Query**: nh definition of any person aggrieved

**High chunk** `ms5k_c_002668_000` (rank 4, doc ms5k_doc_002668)

Title: 

aggrieved person or to order the performance of an act or a series of acts designed to eliminate the effect of any unlawful practice found. (5) The commissioner may order the respondent to eliminate the effects of any unlawful

**High claim**: the commissioner may order the performance of an act or a series of acts designed to eliminate the effect of any unlawful practice found

**Low chunk** `ms5k_c_002671_000` (rank 122, doc ms5k_doc_002671)

Title: 

Nothing in this rule will be construed to limit or alter the statutory powers of the. commissioner to protect the rights of persons similarly situated to the [complainant] aggrieved person or to order the performance of an act or a series of acts designed to. eliminate the effect of any unlawful practice found.

**Low claim**: the commissioner may order the performance of an act or a series of acts designed to eliminate the effect of any unlawful practice found

- Claim similarity: 1.0
- Shared entities: commissioner
- High/low chunk text Jaccard: 0.4688

---

## M05 — msmarco5k — query 513958

**Query**: the ________ nerves regulate essential involuntary body functions

**High chunk** `ms5k_c_004813_000` (rank 3, doc ms5k_doc_004813)

Title: 

The cells in nervous tissue that generate and conduct impulses are called neurons or nerve cells. These cells have three principal parts: the dendrites, the cell body, and one axon. The main part of the cell, the part that carries on the general functions, is the cell body.ervous tissue also includes cells that do not transmit impulses, but instead support the activities of the neurons. These are the glial cells (neuroglial cells), together termed the neuroglia. Supporting, or glia, cells bind neurons together and insulate the neurons.

**High claim**: glial cells do not transmit impulses they support neuron activities and bind and insulate neurons

**Low chunk** `ms5k_c_001740_000` (rank 38, doc ms5k_doc_001740)

Title: 

Cell Body. In many ways, the cell body is similar to other types of cells. It has a nucleus with at least one nucleolus and contains many of the typical cytoplasmic organelles. It lacks centrioles, however.lial (Neuroglial) cells do not conduct nerve impulses, but, instead, support, nourish, and protect the neurons. Glial cells are far more numerous than neurons and, unlike neurons, are capable of mitosis.

**Low claim**: glial cells do not conduct nerve impulses but support nourish and protect neurons

- Claim similarity: 0.890485
- Shared entities: cell body, glial cells, neurons
- High/low chunk text Jaccard: 0.209

---

## M06 — msmarco5k — query 543342

**Query**: weather in austin texas in march

**High chunk** `ms5k_c_000706_000` (rank 4, doc ms5k_doc_000706)

Title: 

Average Temperatures for Texas in March Average temperatures for March at cities, towns, parks and lakes throughout Texas are listed below. The tables give the normal maximum and minimum temperatures based on weather data collected from 1981 to 2010 by the US National Climatic Data Center.

**High claim**: the tables give normal maximum and minimum temperatures based on weather data collected from 1981 to 2010 by the us national climatic data center

**Low chunk** `ms5k_c_004694_000` (rank 68, doc ms5k_doc_004694)

Title: 

Average Temperatures for Italy in June. Average temperatures for June at cities and vacation spots all over Italy are listed below in degrees Celsius and Fahrenheit. The tables give the normals for maximum and minimum monthly temperatures based on weather data collected from 1971 to 2000.verage Temperatures for Italy in June. Average temperatures for June at cities and vacation spots all over Italy are listed below in degrees Celsius and Fahrenheit. The tables give the normals for maximum and minimum monthly temperatures based on weather data collected from 1971 to 2000.

**Low claim**: the tables give normals for maximum and minimum monthly temperatures based on weather data collected from 1971 to 2000

- Claim similarity: 0.875931
- Shared entities: average temperatures, cities
- High/low chunk text Jaccard: 0.3333

---

## M07 — msmarco5k — query 564862

**Query**: what are silicates?

**High chunk** `ms5k_c_000541_000` (rank 3, doc ms5k_doc_000541)

Title: 

For anion, see Orthosilicate (ion). Silicate minerals are rock-forming minerals made up of silicate groups. They are the largest and most important class of rock-forming minerals and make up approximately 90 percent of the Earth's crust. They are classified based on the structure of their silicate groups, which contain different ratios of silicon and oxygen.

**High claim**: silicate minerals make up approximately 90 percent of the earth s crust

**Low chunk** `ms5k_c_004158_000` (rank 21, doc ms5k_doc_004158)

Title: 

The most common mineral element in Earth's crust is Silica, in a percentage of 27 point seven percent, the second most abundant mineral is Aluminum, with an eight percent … and third Iron, with a five percent.

**Low claim**: silica is the most common mineral element in earth s crust

- Claim similarity: 0.880747
- Shared entities: (none)
- High/low chunk text Jaccard: 0.093

---

## M08 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001476_000` (rank 1, doc ms5k_doc_001476)

Title: 

Melba Rounds (1 serving) calories: 10, fat: 0g, carbs: 2g, protein: 0g. 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**High claim**: calories burned for biking cycling is listed for 20 22 km h and 23 25 km h

**Low chunk** `ms5k_c_001477_000` (rank 21, doc ms5k_doc_001477)

Title: 

Ingredient specific calorie information from our recipes: 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**Low claim**: it lists calories burned for biking cycling at 20 22 km h and 23 25 km h with corresponding per kilometer time ranges

- Claim similarity: 0.94782
- Shared entities: 20 22 km h, 23 25 km h, calories burned for biking cycling
- High/low chunk text Jaccard: 0.3529

---

## M09 — msmarco5k — query 698805

**Query**: what is a salpingectomies

**High chunk** `ms5k_c_000333_000` (rank 2, doc ms5k_doc_000333)

Title: 

Salpingectomy for Ovarian Cancer Prevention. ABSTRACT: Ovarian cancer has the highest mortality rate out of all types of gynecologic cancer and is the fifth leading cause of cancer deaths among women.

**High claim**: ovarian cancer has the highest mortality rate among all types of gynecologic cancer

**Low chunk** `ms5k_c_000330_000` (rank 1573, doc ms5k_doc_000330)

Title: 

Ovarian cancer has the highest mortality rate out of all types of gynecologic cancer and is the fifth leading cause of cancer deaths among women (1). The overall survival rate for women with epithelial ovarian cancer has improved marginally in the past 50 years.

**Low claim**: ovarian cancer has the highest mortality rate out of all types of gynecologic cancer and is the fifth leading cause of cancer deaths among women 1

- Claim similarity: 0.953824
- Shared entities: (none)
- High/low chunk text Jaccard: 0.6154

---

## M10 — msmarco5k — query 710796

**Query**: what is an abutter?

**High chunk** `ms5k_c_000932_000` (rank 5, doc ms5k_doc_000932)

Title: 

2. a pair of draft animals fastened together by a yoke. 3. something resembling a yoke in form or use. 4. a frame fitting a person's neck and shoulders, for carrying a pair of buckets or the like. 5. an agency of oppression, servitude, etc.

**High claim**: a yoke can refer to a pair of draft animals fastened together by a yoke

**Low chunk** `ms5k_c_000931_000` (rank 26, doc ms5k_doc_000931)

Title: 

Definition of YOKE for Kids. 1. : a wooden bar or frame by which two work animals (as oxen) are harnessed at the heads or necks for drawing a plow or load. 2. : a frame fitted to a person's shoulders to carry a load in two equal parts. 3. : a clamp that holds or connects two parts. 4. plural usually yoke: two animals yoked together.

**Low claim**: a yoke can mean two animals yoked together

- Claim similarity: 0.852678
- Shared entities: yoke
- High/low chunk text Jaccard: 0.1304

---

## M11 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001474_000` (rank 2, doc ms5k_doc_001474)

Title: 

Calories in Devonsheer Melba Rounds - Garlic - 5 pieces. *Percent Daily Values are based on a 2,000 calorie diet. Your daily values may be higher or lower depending on your calorie needs. Some of these foods were entered by users and are subject to error.

**High claim**: percent daily values are based on a 2 000 calorie diet

**Low chunk** `ms5k_c_003011_000` (rank 1399, doc ms5k_doc_003011)

Title: 

Mcdonalds - Grilled Chicken, Patty Only. *Percent Daily Values are based on a 2000 calorie diet. Your daily values may be higher or lower depending on your calorie needs.

**Low claim**: percent daily values are based on a 2000 calorie diet

- Claim similarity: 0.904974
- Shared entities: calorie needs, daily values, percent daily values
- High/low chunk text Jaccard: 0.3871

---

## M12 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001475_000` (rank 5, doc ms5k_doc_001475)

Title: 

Calories in Melba Snacks - Old London 4 pieces. *Percent Daily Values are based on a 2,000 calorie diet. Your daily values may be higher or lower depending on your calorie needs. Some of these foods were entered by users and are subject to error.

**High claim**: percent daily values are based on a 2 000 calorie diet

**Low chunk** `ms5k_c_003011_000` (rank 1399, doc ms5k_doc_003011)

Title: 

Mcdonalds - Grilled Chicken, Patty Only. *Percent Daily Values are based on a 2000 calorie diet. Your daily values may be higher or lower depending on your calorie needs.

**Low claim**: percent daily values are based on a 2000 calorie diet

- Claim similarity: 0.904974
- Shared entities: calorie needs, daily values, percent daily values
- High/low chunk text Jaccard: 0.3871

---
