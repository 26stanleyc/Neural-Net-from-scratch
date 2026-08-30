/*
 * A configurable feed-forward neural network (N-layer architecture) that can run normally (just forward inference) 
 * or perform supervised learning via backpropagation
 * 
 * Table of Contents (Methods in Order):
 *
 * public Perceptron()
 * public void setConfig(String configFile) throws java.io.IOException
 * public void populateInputTable()
 * public void populateTruthTable()
 * public void echoConfig()
 * public double randomize(double lower, double upper)
 * public double sigmoid(double t)
 * public double sigmoidDeriv(double t)
 * public double identity(double t)
 * public double identityDeriv(double t)
 * public double tanh(double t)
 * public double tanhDeriv(double t)
 * public double activationFunc(double t)
 * public double activationFuncDeriv(double t)
 * public void loadWeights()
 * public void saveWeights()
 * public void allocateMemory()
 * public void echoInput()
 * public void populateArrays()
 * public void loadCase(int c)
 * public void train()
 * public double runForTrain(int c)
 * public void runForRun()
 * public void runAllCases()
 * public static void main(String[] args)
*/
/**
 * @author Stanley Chen
 * @version April 29, 2026
 */
public class Perceptron
{
   double learningRate;
   int maxIterations;
   double errorThreshold;

   int numActivationLayers;
   int[] layerSizes; 
   int numOutputs;

   int numConnectLayers;

   double randUpperBound;  //upper bound of the randomize function
   double randLowerBound;  //lower bound of the randomize function
          
   double[][] act;

   double[][] truthTable;  //truth table
   double[][] inputCases;

   double[][][] w;         //weight array

   boolean isTraining;
   boolean option;         //option for initializing weight values
   int numCases;           //number of run/train cases

   double[][] theta;

   double[][] psi;

   boolean save_file;
   String save_file_name;
   String load_file_name;

   String activationFunctionName;

   String inputFileName;       // path to the binary input cases file
   String truthTableFileName;  // path to the text truth table file

   final int INPUTLAYER = 0;
   final int HIDDENLAYER1 = 1;
   int outputLayerIndex;

   int keepAlive;
/**
 * Constructs the perceptron
 */
   public Perceptron()
   {
   }
/**
 * Reads all configuration values from a control file using ConfigParser.
 * @param configFile the path to the configuration control file
 */
   public void setConfig(String configFile) throws java.io.IOException
   {
      ConfigParser config = new ConfigParser(configFile);

      this.numActivationLayers = config.getInt("numActivationLayers");
      this.numConnectLayers = this.numActivationLayers - 1;
      this.outputLayerIndex = this.numActivationLayers - 1;

      String layerSizesStr = config.getString("layerSizes");
      String[] parts = layerSizesStr.split(",");

      if (parts.length != this.numActivationLayers)
      {
         throw new IllegalArgumentException(
            "Mismatch in config: numActivationLayers = " + this.numActivationLayers +
            ", but layerSizes has " + parts.length + " entries."
         );
      }

      this.layerSizes = new int[this.numActivationLayers];

      for (int i = 0; i < this.numActivationLayers; i++)
      {
         this.layerSizes[i] = Integer.parseInt(parts[i].trim());
      }
      int n = outputLayerIndex;
      this.numOutputs = this.layerSizes[n];

      this.isTraining = config.getBoolean("isTraining");

      this.option = config.getBoolean("randomizeWeights");
      this.randLowerBound = config.getDouble("randLowerBound");
      this.randUpperBound = config.getDouble("randUpperBound");

      this.maxIterations = config.getInt("maxIterations");
      this.learningRate = config.getDouble("learningRate");
      this.errorThreshold = config.getDouble("errorThreshold");

      this.numCases = config.getInt("numCases");

      this.inputFileName = config.getString("inputFile");
      if (isTraining)
      {
         this.truthTableFileName = config.getString("truthTableFile");
      }
      else
      {
         this.truthTableFileName = null;
      }

      this.save_file = config.getBoolean("saveWeights");
      this.save_file_name = config.getString("saveWeightsFile");
      this.load_file_name = config.getString("loadWeightsFile");

      this.keepAlive = config.getInt("keepAlive");
   } //public void setConfig(String configFile) throws java.io.IOException
/**   
* Reads input activation cases from a binary file of doubles.
*/
   public void populateInputTable()          
   {
      try
      {
         java.io.DataInputStream in =
            new java.io.DataInputStream(
               new java.io.BufferedInputStream(
                  new java.io.FileInputStream(inputFileName)));

         for (int c = 0; c < numCases; c++)
         {
            for (int k = 0; k < layerSizes[INPUTLAYER]; k++)
            {
               inputCases[c][k] = in.readDouble();
            }
         }

         in.close();
      } // try
      catch (java.io.IOException e)
      {
         System.out.println("Error reading input file: " + inputFileName);
         e.printStackTrace();
         System.exit(1);
      }
   } // public void populateInputTable()

/**
* Reads truth table values from a text file.
*/
   public void populateTruthTable()
   {
      if (isTraining && truthTable != null)
      {
         try
         {
            java.io.BufferedReader reader = 
               new java.io.BufferedReader(
                  new java.io.FileReader(truthTableFileName));

            String line;
            int c = 0;

            while ((line = reader.readLine()) != null && c < numCases)
            {
               line = line.trim();
               if (line.isEmpty())
               {
                  continue;
               }

               String[] tokens = line.split("\\s+");

               for (int i = 0; i < numOutputs; i++)
               {
                  truthTable[c][i] = Double.parseDouble(tokens[i]);
               }

               c++;
            } // while ((line = reader.readLine()) != null && c < numCases)

            reader.close();
         } // try 
         catch (java.io.IOException e)
         {
            System.out.println("Error reading truth table file: " + truthTableFileName);
            e.printStackTrace();
            System.exit(1);
         }
      } // if (isTraining && truthTable != null)
   } // public void populateTruthTable()

/**
 * Echoes back important information about the environment variables/configuration used for training
 */
   public void echoConfig()
   {
      System.out.println("Network Configuration");

      System.out.print(" Layers : ");
      for (int n = 0; n < numActivationLayers; n++)
      {
         System.out.print(layerSizes[n]);
         if (n < numActivationLayers - 1)
         {
            System.out.print("-");
         }
      }
      System.out.println();

      System.out.println(" Activation Layers : " + numActivationLayers);
      System.out.println(" Connection Layers : " + numConnectLayers);

      System.out.println("Runtime Mode");
      if (isTraining)
         System.out.println(" Mode : TRAINING");
      else
         System.out.println(" Mode : RUN ONLY");

      System.out.println("Weight Initialization");
      if (option)
         System.out.println(" Initialization : RANDOM");
      else
         System.out.println(" Initialization : LOADED FROM FILE - " + load_file_name);

      if (option)
         System.out.println(" Random Range : [" + randLowerBound + ", " + randUpperBound + "]");

      if (isTraining)
      {
         System.out.println("Training Parameters");
         System.out.println(" Learning Rate        : " + learningRate);
         System.out.println(" Max Iterations       : " + maxIterations);
         System.out.println(" Error Threshold      : " + errorThreshold);
         System.out.println(" Number of Cases      : " + numCases);
         System.out.println(" Keep Alive Interval  : " + keepAlive);
      }

      System.out.println("Data Files");
      System.out.println(" Input File           : " + inputFileName);

      if (isTraining)
         System.out.println(" Truth Table File     : " + truthTableFileName);

      if (save_file)
      {
         System.out.println();
         System.out.println("WEIGHTS SAVED TO FILE - " + save_file_name);
      }
   } //public void echoConfig()
/**
 * Generates a random double between the lower and upper specified bounds
 */
   public double randomize(double lower, double upper)
   {
      double r = (Math.random() * (upper - lower)) + lower;
      return r;
   }
/**
 * Sigmoid function
 * @param t value passed into the sigmoid function
 * @return the output of the sigmoid function
 */
   public double sigmoid(double t) 
   {
      return 1.0 / (1.0 + Math.exp(-t));
   }
/**
 * Derivative of sigmoid function
 * @param t value passed into the sigmoid derivative function
 * @return the output of the sigmoid derivative function
 */
   public double sigmoidDeriv(double t) 
   {
      double v = sigmoid(t);
      return v * (1.0 - v);
   }
/**
 * Function which returns itself
 * @param t value passed into the function
 * @return the input value
 */
   public double identity(double t)
   {
      return t;
   }
/**
 * Function which returns itself
 * @param t value passed into the function
 * @return the output of the identity derivative function
 */
   public double identityDeriv(double t)
   {
      return 1.0;
   }
/**
 * Hyperbolic tangent function
 * @param t value passed into the function
 * @return the output of the hyperbolic tangent function
 */
public double tanh(double t)
{
   double eps = (t < 0.0) ? 1.0 :- 1.0;
   double epsexp = Math.exp(eps * 2.0 * t);
   double tan = eps * (epsexp - 1.0)/(epsexp + 1.0);
   return tan;
}
/**
 * Hyperbolic tangent derivative function 
 * @param t value passed into the function
 * @return the output of the hyperbolic tangent derivative function
 */
public double tanhDeriv(double t)
{
   double v = tanh(t);
   return 1.0 - v * v;
}
/**
 * Calls the user-configurable activation function
 * @param t value passed into the activation function
 * @return the output of the activation function
 */
   public double activationFunc(double t)
   {
      return sigmoid(t);
   } //public double activationFunc(double t)

/**
* Calls the user-configurable activation function derivative
* @param t value passed into the activation function derivative
* @return the output of the activation function derivative
*/
   public double activationFuncDeriv(double t)
   {
      return sigmoidDeriv(t);
   } //public double activationFuncDeriv(double t)
/**
 * Loads weights from a binary file
 */
   public void loadWeights()
   {
      if (load_file_name == null || load_file_name.equals(""))
      {
         System.out.println("No load file name specified.");
         return;
      }

      try
      {
         java.io.DataInputStream in =
            new java.io.DataInputStream(
               new java.io.BufferedInputStream(
                  new java.io.FileInputStream(load_file_name)));

         int fNumActivationLayers = in.readInt();

         if (fNumActivationLayers != numActivationLayers)
         {
            System.out.println("Network configuration mismatch: number of activation layers differs.");
            in.close();
            System.exit(1);
            return;
         }

         int[] fLayerSizes = new int[fNumActivationLayers];
         for (int n = 0; n < fNumActivationLayers; n++)
         {
            fLayerSizes[n] = in.readInt();
         }

         for (int n = 0; n < numActivationLayers; n++)
         {
            if (fLayerSizes[n] != layerSizes[n])
            {
               System.out.println("Network configuration mismatch at activation layer " + n + ".");
               in.close();
               System.exit(1);
               return;
            }
         }

         for (int n = 0; n < numConnectLayers; n++)
         {
            for (int j = 0; j < layerSizes[n]; j++)
            {
               for (int k = 0; k < layerSizes[n + 1]; k++)
               {
                  w[n][j][k] = in.readDouble();
               }
            }
         }

         in.close();
         System.out.println("Weights loaded from: " + load_file_name);
      }
      catch (java.io.IOException e)
      {
         System.out.println("Error loading weights file.");
      }
   } //public void loadWeights()
/**
 * Saves weights to a binary file
 */
   public void saveWeights()
   {
      if (save_file_name == null || save_file_name.equals(""))
      {
         System.out.println("No save file name specified.");
         return;
      }

      try
      {
         java.io.DataOutputStream out =
            new java.io.DataOutputStream(
               new java.io.BufferedOutputStream(
                  new java.io.FileOutputStream(save_file_name)));

         out.writeInt(numActivationLayers);
         for (int n = 0; n < numActivationLayers; n++)
         {
            out.writeInt(layerSizes[n]);
         }

         for (int n = 0; n < numConnectLayers; n++)
         {
            for (int j = 0; j < layerSizes[n]; j++)
            {
               for (int k = 0; k < layerSizes[n + 1]; k++)
               {
                  out.writeDouble(w[n][j][k]);
               }
            }
         }

         out.close();
         System.out.println("Weights saved to: " + save_file_name);
      }
      catch (java.io.IOException e)
      {
         System.out.println("Error saving weights file.");
      }
   } //public void saveWeights()
/**
 * Allocates the memory for all arrays used 
 */
   public void allocateMemory()
   {
      act = new double[numActivationLayers][];
      for (int n = 0; n < numActivationLayers; n++)
      {
         act[n] = new double[layerSizes[n]];
      }

      w = new double[numConnectLayers][][];
      for (int n = 0; n < numConnectLayers; n++)
      {
         w[n] = new double[layerSizes[n]][layerSizes[n + 1]];
      }

      inputCases = new double[numCases][layerSizes[0]];              

      if (isTraining)
      {
         truthTable = new double[numCases][layerSizes[numActivationLayers - 1]];

         theta = new double[numActivationLayers][];
         for (int n = HIDDENLAYER1; n < numActivationLayers; n++)
         {
            theta[n] = new double[layerSizes[n]];
         }

         psi = new double[numActivationLayers][];
         for (int n = HIDDENLAYER1; n < numActivationLayers; n++)
         {
            psi[n] = new double[layerSizes[n]];
         }
      }
      else
      {
         truthTable = null;
         theta = null;
         psi = null;
      } //if (isTraining)
   } //public void allocateMemory()
/**
 * Echoes the inputted values 
 */
   public void echoInput()
   {
      System.out.println("Inputs:");
      for (int j = 0; j < numCases; j++)
      {
         for (int k = 0; k < layerSizes[INPUTLAYER]; k++)
         {
            System.out.print(inputCases[j][k] + " ");
         }
         System.out.println("");
      }
      System.out.println("");
   } //public void echoInput()
/**
 * Populates the input cases and truth table, then initializes all network
 * weights according to the selected initialization option.
 */
public void populateArrays()
{
   populateInputTable();

   if (isTraining)
   {
      populateTruthTable();
   }

   if (!option)
   {
      loadWeights();
   }
   else
   {
      for (int n = 0; n < numConnectLayers; n++)
      {
         for (int j = 0; j < layerSizes[n]; j++)
         {
            for (int k = 0; k < layerSizes[n + 1]; k++)
            {
               w[n][j][k] = randomize(randLowerBound, randUpperBound);
            }
         }
      } // for (int n = 0; n < numConnectLayers; n++)
   } // if (!option)
} // public void populateArrays()
/**
 * Loads each case for training or running
 */
public void loadCase(int c)
{
   int n = INPUTLAYER;
   for (int k = 0; k < layerSizes[INPUTLAYER]; k++)
   {
      act[n][k] = inputCases[c][k];          //again, magic number maybe?? should i replace with a constant
   }
}
/**
 * Trains the neural network using gradient descent to minimize the output error
 * over all training cases until convergence or the maximum iteration limit.
 */
   public void train()
   {
      long startTime = System.nanoTime();

      boolean hitMaxIter = false;
      boolean hitErrThresh = false;

      int iter = 0;
      double avgErr = Double.MAX_VALUE;

      while (iter < maxIterations && avgErr > errorThreshold)
      {
         iter++;
         avgErr = 0.0;

         for (int c = 0; c < numCases; c++)
         {
            loadCase(c);

            double twoTimesTotalError = runForTrain(c);

            for (int n = outputLayerIndex - 1; n > HIDDENLAYER1; n--)
            {
               for (int j = 0; j < layerSizes[n]; j++)
               {
                  double omega = 0.0;

                  for (int k = 0; k < layerSizes[n + 1]; k++)
                  {
                     omega += psi[n + 1][k] * w[n][j][k];
                     w[n][j][k] += learningRate * act[n][j] * psi[n + 1][k];
                  }

                  psi[n][j] = omega * activationFuncDeriv(theta[n][j]);
               }
            } // for (int n = outputLayerIndex - 1; n > 1; n--)

            int n = HIDDENLAYER1;

            for (int k = 0; k < layerSizes[n]; k++)
            {
               double omega = 0.0;

               for (int j = 0; j < layerSizes[n + 1]; j++)
               {
                  omega += psi[n + 1][j] * w[n][k][j];
                  w[n][k][j] += learningRate * act[n][k] * psi[n + 1][j];
               }

               psi[n][k] = omega * activationFuncDeriv(theta[n][k]);

               for (int m = 0; m < layerSizes[INPUTLAYER]; m++)
               {
                  w[INPUTLAYER][m][k] += learningRate * act[INPUTLAYER][m] * psi[n][k];
               }
            } // for (int k = 0; k < layerSizes[n]; k++)

            avgErr += twoTimesTotalError;
         }

         avgErr /= (double)(2 * numCases);

         if ((keepAlive != 0) && ((iter % keepAlive) == 0))
         {
            System.out.printf("Iteration %d, Error = %f\n", iter, avgErr);
         }
      } // while (iter < maxIterations && avgErr > errorThreshold)

      hitErrThresh = (avgErr <= errorThreshold);       //determine the exit reason
      hitMaxIter   = (iter >= maxIterations);          //determine the exit reason

      System.out.println("Training Exit Information");

      if (hitErrThresh && hitMaxIter)
      {
         System.out.println(" Reason: Error threshold reached AND max iterations reached");
      }
      else if (hitErrThresh)
      {
         System.out.println(" Reason: Error threshold reached");
      }
      else if (hitMaxIter)
      {
         System.out.println(" Reason: Max iterations reached");
      }
      else
      {
         System.out.println(" Reason: Unknown termination");
      }

      System.out.println("  Iterations reached    : " + iter);
      System.out.println("  Average error reached : " + avgErr);

      System.out.println("\nFinal Outputs After Training");

      runAllCases();

      long endTime = System.nanoTime();    //stop the timer
      long elapsedMs = (endTime - startTime) / 1_000_000L;

      System.out.println("\nTraining Time (ms): " + elapsedMs);
   } //public void train()
/**
 * Performs a forward pass through the network while keeping track of variables needed for training
 */
   public double runForTrain(int c)
   {
      double omega;
      double twoTimesTotalError = 0.0;

      for (int n = HIDDENLAYER1; n < numConnectLayers; n++)                          // forward pass through hidden layers
      {
         for (int k = 0; k < layerSizes[n]; k++)
         {
            theta[n][k] = 0.0;

            for (int j = 0; j < layerSizes[n - 1]; j++)
            {
               theta[n][k] += act[n - 1][j] * w[n - 1][j][k];
            }

            act[n][k] = activationFunc(theta[n][k]);
         } //for (int k = 0; k < layerSizes[n]; k++)
      } //for (int n = HIDDENLAYER1; n < numConnectLayers; n++)

      int n = outputLayerIndex;                                
      for (int k = 0; k < layerSizes[n]; k++)
      {
         theta[n][k] = 0.0;

         for (int j = 0; j < layerSizes[n - 1]; j++)
         {
            theta[n][k] += act[n - 1][j] * w[n - 1][j][k];
         }

         act[n][k] = activationFunc(theta[n][k]);

         omega = truthTable[c][k] - act[n][k];
         psi[n][k] = omega * activationFuncDeriv(theta[n][k]);

         twoTimesTotalError += omega * omega;
      } //for (int k = 0; k < layerSizes[n]; k++)

      return twoTimesTotalError;
   } //public void runForTrain()
/**
 * Performs a forward pass through the network to compute the output for the current input case
 */
   public void runForRun()
   {
      for (int n = HIDDENLAYER1; n < numActivationLayers; n++)
      {
         for (int k = 0; k < layerSizes[n]; k++)
         {
            double thetaLocal = 0.0;

            for (int j = 0; j < layerSizes[n - 1]; j++)
            {
               thetaLocal += act[n - 1][j] * w[n - 1][j][k];
            }

            act[n][k] = activationFunc(thetaLocal);
         } //for (int k = 0; k < layerSizes[n]; k++)
      } //for (int n = HIDDENLAYER1; n < numActivationLayers; n++)
   } //public void runForRun()
/**
 * Performs running for running on all cases
 */
public void runAllCases()
{
   long startTime = 0;
   startTime = System.nanoTime();   //start the timer
   int n = outputLayerIndex;

   for (int c = 0; c < numCases; c++)
   {
      loadCase(c);
      runForRun();

      for (int i = 0; i < numOutputs; i++)
      {
         System.out.printf("%.4f ", act[n][i]);
      }
      System.out.println();
   } //for (int c = 0; c < numCases; c++)

   long endTime = System.nanoTime();                      //stop the timer
   long elapsedMs = (endTime - startTime) / 1_000_000L;   //convert the time to milliseconds
   System.out.println("Running Time (ms): " + elapsedMs);
}

/**
 * Main function which initalizes a new Perceptron, allows the user to modify the configurable elements, echoes those elements back to the user, allocates the
 * memory for all the arrays, populates those arrays, and then either performs training or running based on user preference
 * @param args
 */
   public static void main(String[] args)
   {
      Perceptron net = new Perceptron();

      String configFile;

      if (args.length > 0)
      {
         configFile = args[0];
      }
      else
      {
         configFile = "config.txt";   
      }

      try
      {
         net.setConfig(configFile);
      }
      catch (Exception e)
      {
         System.out.println("Error reading config file: " + configFile);
         e.printStackTrace();
         System.exit(1);
      }

      net.echoConfig();
      net.allocateMemory();
      net.populateArrays();
      net.echoInput();

      if (net.isTraining)
      {
         net.train();
      }
      else
      {
         net.runAllCases();
      }
      
      if (net.save_file)
      {
         net.saveWeights();
      }
   } // public static void main(String[] args)

} //public class Perceptron

