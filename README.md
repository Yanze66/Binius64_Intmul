# Binius64_Intmul


In multiplier fold, it's a multiplier targeting GF(2^128) with increasingly aggressive optimization strategies.

    1. A executable file to generate dictionary
    2. A executable file as prototype
    2. Multiplier source code with its testbench on 32768 pairs of random number.

In cross-compile fold, it's a executable object running on edge device. 

In phase fold, the proof of integer multiplication reduction is further seperated.


# Official document and source code  

Official post: https://www.binius.xyz/basics/binius-v0/m3/definition/

Official src (in Rust): https://github.com/IrreducibleOSS/binius64.git

<!--
# Evaluation of the GF(2^128) Multiplier.

Due to space limitations, some evaluations were not shown in the manuscript, and they are presented here for reference. 

The evaluation is performed using Vitis 2025.1, To reproduce these number, make sure you have installed the corresponding devices. Here are the steps tp reproduce:

        1. Open the Vitis and set a workspace 
        2. In navigation, add new HLS exponents and load the multiplier :Multiplier/gf_mul.cpp
        3. Pick the platform you have interest
        4. C-synthesis for the hardware resources information, frequency, and delay. (set an aggresive timing to maximize the frequency)
        5. C/RTL cosimulation for throughput
        

## Performance Across FPGA Devices

| Target Device             | Family                 |     FF |    LUT | Freq. (MHz) | Delay (µs) | Throughput (Gb/s) |
| ------------------------- | ---------------------- | -----: | -----: | ----------: | ---------: | ----------------: |
| xc7a200t-fbg676-3         | Artix-7                |  7,995 | 11,718 |      383.87 |     170.64 |             24.57 |
| xcau7p-fcva289-2-i        | Artix UltraScale+      |  6,479 | 11,630 |    1,150.75 |      56.92 |             73.67 |
| xc7k420tffg901-3          | Kintex-7               |  5,534 | 11,699 |      634.12 |     103.30 |             40.59 |
| xcku9p-ffve900-3-e        | Kintex UltraScale+     |  6,220 | 11,632 |    1,201.95 |      54.50 |             76.94 |
| xc7vx415t-ffv1158-3       | Virtex-7               | 25,199 | 13,636 |      483.08 |     135.60 |             30.92 |
| xcvu7p_CIV-flvb2104-3-e   | Virtex UltraScale+     |  5,277 | 11,709 |    1,207.18 |      54.26 |             77.28 |
| xczu5eg-sfvc784-3-e       | Zynq UltraScale+ MPSoC |  7,609 | 11,710 |    1,218.03 |      53.78 |             77.97 |
| xcvc1902-vsva2197-2MP-e-S | VCK190                 |  6,879 | 14,018 |    1,129.40 |      58.00 |             72.30 |


##  Baseline of the extended binary field multiplier on GPU and CPU platforms. 

| Work | Platform                                 | Degree | Ave. Runtime (ns) | Throughput (Gb/s) |
| ---- | ---------------------------------------- | -----: | ----------------: | ----------------: |
| [1]  | GTX TITAN-X                              |    256 |              7.90 |             32.40 |
| [1]  | GTX TITAN-X                              |    192 |              5.10 |             37.64 |
| [1]  | GTX TITAN-X                              |    128 |              2.60 |             49.20 |
| [1]  | GTX TITAN-X                              |     64 |              0.47 |            133.76 |
| [1]  | GTX TITAN-X                              |     32 |             0.317 |            100.80 |
| [1]  | Intel Xeon E5-2620 v2                    |     64 |             46.53 |              1.35 |
| [1]  | Intel Xeon E5-2620 v2                    |     32 |             43.76 |              0.73 |
| [2]  | Intel official carry-less multiplication |    128 |             16.65 |              7.68 |
| [3]  | Intel Core i7 CPU @2.8 GHz               |     16 |               N/A |              4.00 |
| [4]  | Intel Core i7 CPU @3.4 GHz               |     16 |               N/A |             64.00 |
| [4]  | Intel Core i7 CPU @3.4 GHz               |     32 |               N/A |             48.00 |


[1] Ben-Sasson, Eli, et al. "Fast multiplication in binary fields on gpus via register cache. " Proceedings of the 2016 International Conference on Supercomputing. 2016. 

[2] Gueron, Shay, and Michael E. Kounavis. "Intel® carry-less multiplication instruction and its usage for computing the GCM mode." White Paper 10 (2010). 

[3] S. Kalcher and V. Lindenstruth, "Accelerating Galois Field Arithmetic for Reed-Solomon Erasure Codes in Storage Applications," 2011 IEEE International Conference on Cluster Computing, Austin, TX, USA, 2011, pp. 290-298, doi: 10.1109/CLUSTER.2011.40. 

[4] Plank, James S., Kevin M. Greenan, and Ethan L. Miller. "Screaming fast galois field arithmetic using intel simd extensions." (2013). 

## System-level power consumption for multiplication. 

This is the system-level power captured from AMD-Xilinx system controller. Detailed information can be found in https://docs.amd.com/r/en-US/VCK190/VMK180-Board-Evaluation-and-Management-BEAM-Tool-User-Guide-UG1573/Versal-Power-Tool 

| Rail / Domain          | Volts (V) | Amps (A) |   Watts (W) |
| ---------------------- | --------: | -------: | ----------: |
| VADJ_FMC               |     1.502 |   0.0063 |      0.0094 |
| **FMC Domain**         |         — |        — |  **0.0094** |
| MGTYAVCC               |     0.873 |   0.2437 |      0.2127 |
| MGTYAVTT               |     1.201 |   0.1450 |      0.1742 |
| MGTYVCCAUX             |     1.499 |   0.0015 |      0.0022 |
| **Transceiver Domain** |         — |        — |  **0.3891** |
| VCCINT                 |     0.809 |   3.0300 |      2.4505 |
| VCC1V8                 |     1.801 |   0.0070 |      0.0126 |
| VCC3V3                 |     3.320 |   0.0075 |      0.0249 |
| VCC1V2                 |     1.202 |   0.4795 |      0.5766 |
| VCC1V1                 |     1.104 |   1.0755 |      1.1871 |
| VCC_RAM                |     0.800 |   0.0735 |      0.0588 |
| VCCAUX                 |     1.504 |   1.0290 |      1.5474 |
| **PL Domain**          |         — |        — |  **5.8579** |
| VCC_SOC                |     0.807 |   5.9750 |      4.8248 |
| **System Domain**      |         — |        — |  **4.8248** |
| VCC_PSFP               |     0.799 |   0.1840 |      0.1470 |
| **FPD**                |         — |        — |  **0.1470** |
| VCC_PSLP               |     0.797 |   0.2115 |      0.1687 |
| **LPD**                |         — |        — |  **0.1687** |
| VCC_PMC                |     0.799 |   0.1425 |      0.1138 |
| VCCO_MIO               |     1.804 |   0.0720 |      0.1299 |
| VCCAUX_PMC             |     1.495 |   0.0725 |      0.1084 |
| **PMC Domain**         |         — |        — |  **0.3521** |
| **Total**              |         — |        — | **11.7489** |


## System-level power consumption for a phase. 
| Rail / Domain          | Volts (V) | Amps (A) |   Watts (W) |
| ---------------------- | --------: | -------: | ----------: |
| VADJ_FMC               |     1.502 |   0.0063 |      0.0094 |
| **FMC Domain**         |         — |        — |  **0.0094** |
| MGTYAVCC               |     0.873 |   0.2425 |      0.2116 |
| MGTYAVTT               |     1.201 |   0.1450 |      0.1742 |
| MGTYVCCAUX             |     1.499 |   0.0015 |      0.0022 |
| **Transceiver Domain** |         — |        — |  **0.3880** |
| VCCINT                 |     0.810 |   4.3500 |      3.5235 |
| VCC1V8                 |     1.801 |   0.0070 |      0.0126 |
| VCC3V3                 |     3.320 |   0.0075 |      0.0249 |
| VCC1V2                 |     1.202 |   0.4800 |      0.5772 |
| VCC1V1                 |     1.104 |   1.0760 |      1.1876 |
| VCC_RAM                |     0.800 |   0.0735 |      0.0588 |
| VCCAUX                 |     1.502 |   1.0265 |      1.5423 |
| **PL Domain**          |         — |        — |  **6.9270** |
| VCC_SOC                |     0.809 |   5.9500 |      4.8121 |
| **System Domain**      |         — |        — |  **4.8121** |
| VCC_PSFP               |     0.799 |   0.1695 |      0.1354 |
| **FPD**                |         — |        — |  **0.1354** |
| VCC_PSLP               |     0.797 |   0.2105 |      0.1679 |
| **LPD**                |         — |        — |  **0.1679** |
| VCC_PMC                |     0.799 |   0.1420 |      0.1134 |
| VCCO_MIO               |     1.805 |   0.0715 |      0.1291 |
| VCCAUX_PMC             |     1.495 |   0.0725 |      0.1084 |
| **PMC Domain**         |         — |        — |  **0.3509** |
| **Total**              |         — |        — | **12.7906** |




# Reference in the rebuttal

[1] Gueron, Shay. "A new interpretation for the GHASH authenticator of AES-GCM." International Symposium on Cyber Security, Cryptology, and Machine Learning. Cham: Springer Nature Switzerland, 2023. 

[2] Lin, Ming-Bo, and Jen-Hua Chuang. "The design of a high-throughput hardware architecture for the AES-GCM algorithm." IEEE Transactions on Consumer Electronics 70.1 (2023): 425-432. 

[3] Hankerson, Darrel, and Alfred Menezes. "Elliptic curves." Encyclopedia of cryptography, security and privacy. Cham: Springer Nature Switzerland, 2025. 801-805. 

[4] Putranto, Dedy Septono Catur, et al. "Another concrete quantum cryptanalysis of binary elliptic curves." Cryptology ePrint Archive (2022). 

[5] Aranha, Diego F., Youssef El Housni, and Aurore Guillevic. "A survey of elliptic curves for proof systems." Designs, Codes and Cryptography 91.11 (2023): 3333-3378. 

[6] Thirumoorthi, Madhan, et al. "An optimized m-term karatsuba-like binary polynomial multiplier for finite field arithmetic." IEEE Transactions on Very Large Scale Integration (VLSI) Systems 30.5 (2022): 603-614. 

[7] Prasad, Mani Shankar, and Shivani Verma. "Irreducible Polynomials: Non-Binary Fields." Recent Advances in Polynomials (2022): 75. 

[8] Brakensiek, Joshua, Sivakanth Gopi, and Visu Makam. "Generic reed-solomon codes achieve list-decoding capacity." Proceedings of the 55th Annual ACM Symposium on Theory of Computing. 2023. 

[9] Ben-Sasson, Eli, et al. "Proximity gaps for Reed–Solomon codes." Journal of the ACM 70.5 (2023): 1-57. 

[10] V. Buterin, “Binius: highly efficient proofs over binary fields,” Vitalik Buterin’s website, Apr. 29, 2024. [Online]. Available: https://vitalik.eth.limo/general/2024/04/29/binius.html 

[11] Lavin, Ryan, et al. "A survey on the applications of zero-knowledge proofs." arXiv preprint arXiv:2408.00243 (2024). 

[12] Ben-Sasson, Eli, et al. "Fast multiplication in binary fields on gpus via register cache. " Proceedings of the 2016 International Conference on Supercomputing. 2016. 

[13] Gueron, Shay, and Michael E. Kounavis. "Intel® carry-less multiplication instruction and its usage for computing the GCM mode." White Paper 10 (2010). 

[14] S. Kalcher and V. Lindenstruth, "Accelerating Galois Field Arithmetic for Reed-Solomon Erasure Codes in Storage Applications," 2011 IEEE International Conference on Cluster Computing, Austin, TX, USA, 2011, pp. 290-298, doi: 10.1109/CLUSTER.2011.40. 

[15] Plank, James S., Kevin M. Greenan, and Ethan L. Miller. "Screaming fast galois field arithmetic using intel simd extensions." (2013). 
-->
