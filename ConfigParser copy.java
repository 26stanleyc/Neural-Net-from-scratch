import java.io.*;
import java.util.*;
 
/**
 * This was heavily modified from https://github.com/teerjk/VarSifter/blob/master/ConfigHandler.java as the original file had deprecated elements
 * Parses a configuration control file for the Perceptron neural network.
 * The config file uses a simple "key = value" format with // comments.
 *
 * @author Stanley Chen
 * @version March 23, 2026
 */
public class ConfigParser
{
   private Map<String, String> properties;
 
/**
 * Constructs a ConfigParser and immediately parses the given file.
 * @param filename the path to the configuration file
 */
   public ConfigParser(String filename) throws IOException
   {
      properties = new HashMap<>();
      parse(filename);
   }
 
/**
 * Reads the configuration file line by line, ignoring comments and blank lines,
 * and stores each key-value pair.
 * @param filename the path to the configuration file
 */
   private void parse(String filename) throws IOException
   {
      BufferedReader reader = new BufferedReader(new FileReader(filename));
      String line;
 
      while ((line = reader.readLine()) != null)
      {
         line = line.trim();
 
         if (line.isEmpty() || line.startsWith("//"))       // skip blank lines and comments
         {
            continue;
         }
 
         int eqIndex = line.indexOf('=');
 
         if (eqIndex < 0)
         {
            continue;                                   
         }
 
         String key = line.substring(0, eqIndex).trim();
         String value = line.substring(eqIndex + 1).trim();
 
         int commentIndex = value.indexOf("//");               // strip inline comments
 
         if (commentIndex >= 0)
         {
            value = value.substring(0, commentIndex).trim();
         }
 
         properties.put(key, value);
 
      } // while ((line = reader.readLine()) != null)
 
      reader.close();
 
   } // private void parse(String filename)
 
/**
 * Returns a string value for the given key.
 * @param key the configuration key
 * @return the value associated with the key
 */
   public String getString(String key)
   {
      String val = properties.get(key);
 
      if (val == null)
      {
         throw new RuntimeException("Missing config key: " + key);
      }
 
      return val;
   } //public String getString(String key)
 
/**
 * Returns an integer value for the given key.
 * @param key the configuration key
 * @return the integer value associated with the key
 */
   public int getInt(String key)
   {
      return Integer.parseInt(getString(key));
   }
 
/**
 * Returns a double value for the given key.
 * @param key the configuration key
 * @return the double value associated with the key
 */
   public double getDouble(String key)
   {
      return Double.parseDouble(getString(key));
   }
 
/**
 * Returns a boolean value for the given key.
 * @param key the configuration key
 * @return the boolean value associated with the key
 */
   public boolean getBoolean(String key)
   {
      return Boolean.parseBoolean(getString(key));
   }
 
} // public class ConfigParser